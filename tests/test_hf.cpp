// Чтение чужих моделей: config.json, раскладка весов, соглашения.
//
// Главное здесь — не то, что файл читается, а то, что читается правильно.
// Расхождения между нашей реализацией и transformers таковы, что неправильно
// прочитанная модель работает и выдаёт связный текст, просто не тот. Поэтому
// каждое соглашение проверяется отдельно, а не только сквозным прогоном.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "nn/model.h"
#include "ops/rope.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

namespace {

// Конфигурация SmolLM2-135M, дословно — это настоящая маленькая модель
// архитектуры Llama, и на ней видно, какие поля встречаются в жизни.
const char* const kSmolConfig = R"({
  "architectures": ["LlamaForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "eos_token_id": 0,
  "hidden_act": "silu",
  "hidden_size": 576,
  "initializer_range": 0.041666666666666664,
  "intermediate_size": 1536,
  "is_llama_config": true,
  "max_position_embeddings": 8192,
  "mlp_bias": false,
  "model_type": "llama",
  "num_attention_heads": 9,
  "num_hidden_layers": 30,
  "num_key_value_heads": 3,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_scaling": null,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.42.3",
  "use_cache": true,
  "vocab_size": 49152
})";

// Поворот позиционными частотами так, как его делает Llama в transformers:
// канал i в паре с каналом i + head_dim/2. Написано здесь по формуле, а не
// заимствовано из нашего кода, — иначе проверка сравнивала бы реализацию
// с самой собой.
std::vector<float> rope_by_halves(const std::vector<float>& input,
                                  int64_t head_dim, int64_t position,
                                  double theta) {
  std::vector<float> out(input.size());
  const int64_t half = head_dim / 2;
  for (int64_t i = 0; i < half; ++i) {
    const double frequency = std::pow(
        theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(position) * frequency;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);

    const double low = input[static_cast<std::size_t>(i)];
    const double high = input[static_cast<std::size_t>(i + half)];
    out[static_cast<std::size_t>(i)] =
        static_cast<float>(low * cosine - high * sine);
    out[static_cast<std::size_t>(i + half)] =
        static_cast<float>(low * sine + high * cosine);
  }
  return out;
}

llm::nn::ModelConfig small_llama() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = true;
  return config;
}

}  // namespace

LLM_TEST(Hf, RopeConventionIsAPermutationOfChannels) {
  // Ключевое утверждение всего импорта: наш поворот соседних пар и поворот
  // половинками из transformers — это одно и то же вращение, записанное в
  // разном порядке каналов. Если это неверно, модель загрузится и будет
  // выдавать связный мусор.
  const int64_t head_dim = 8;
  const int64_t half = head_dim / 2;
  const int64_t position = 5;
  const double theta = 10000.0;

  std::vector<float> source(static_cast<std::size_t>(head_dim));
  for (int64_t i = 0; i < head_dim; ++i) {
    source[static_cast<std::size_t>(i)] =
        static_cast<float>(0.3 * static_cast<double>(i) - 1.1);
  }

  const std::vector<float> theirs =
      rope_by_halves(source, head_dim, position, theta);

  // Тот же вектор, переставленный в наш порядок: наш 2i — их i, наш 2i+1 —
  // их i + half.
  std::vector<float> permuted(static_cast<std::size_t>(head_dim));
  for (int64_t i = 0; i < half; ++i) {
    permuted[static_cast<std::size_t>(2 * i)] =
        source[static_cast<std::size_t>(i)];
    permuted[static_cast<std::size_t>(2 * i + 1)] =
        source[static_cast<std::size_t>(i + half)];
  }

  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({1, head_dim}), permuted);
  const llm::Tensor ours =
      llm::ops::rope(input, position, static_cast<float>(theta));

  for (int64_t i = 0; i < half; ++i) {
    LLM_EXPECT_NEAR(ours(0, 2 * i),
                    static_cast<double>(theirs[static_cast<std::size_t>(i)]),
                    1e-6);
    LLM_EXPECT_NEAR(
        ours(0, 2 * i + 1),
        static_cast<double>(theirs[static_cast<std::size_t>(i + half)]), 1e-6);
  }
}

LLM_TEST(Hf, ChannelPermutationMovesExactlyTheRightRows) {
  // Перестановка на маленькой матрице, где результат можно выписать руками.
  // Две головы по четыре канала: у первой строки 0..3, у второй 4..7.
  const int64_t heads = 2;
  const int64_t head_dim = 4;
  std::vector<float> values;
  for (int64_t row = 0; row < heads * head_dim; ++row) {
    values.push_back(static_cast<float>(row));
  }
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({heads * head_dim, 1}), values);

  const llm::Tensor ours =
      llm::serialize::halves_to_pairs(input, heads, head_dim, head_dim);
  // Голова 0: их 0,1,2,3 -> наши 0,2,1,3.
  LLM_EXPECT_NEAR(ours(0, 0), 0.0, 0.0);
  LLM_EXPECT_NEAR(ours(1, 0), 2.0, 0.0);
  LLM_EXPECT_NEAR(ours(2, 0), 1.0, 0.0);
  LLM_EXPECT_NEAR(ours(3, 0), 3.0, 0.0);
  // Голова 1 переставляется независимо и не подмешивает чужие каналы.
  LLM_EXPECT_NEAR(ours(4, 0), 4.0, 0.0);
  LLM_EXPECT_NEAR(ours(5, 0), 6.0, 0.0);
  LLM_EXPECT_NEAR(ours(6, 0), 5.0, 0.0);
  LLM_EXPECT_NEAR(ours(7, 0), 7.0, 0.0);

  const llm::Tensor back =
      llm::serialize::pairs_to_halves(ours, heads, head_dim, head_dim);
  for (int64_t row = 0; row < heads * head_dim; ++row) {
    LLM_EXPECT_NEAR(back(row, 0), static_cast<double>(row), 0.0);
  }
}

LLM_TEST(Hf, ChannelPermutationCopiesRowsBeyondRotaryDim) {
  // Частичный поворот: переставляются только первые rotary_dim строк головы,
  // остальные копируются как есть. Одно правило закрывает два случая, и здесь
  // проверяются оба сразу — хвост непровёрнутых координат и вторая половина
  // двойной проекции запросов, где лежит вентиль.
  //
  // Две головы по восемь строк, поворачиваются первые четыре. Значения равны
  // номеру строки, поэтому ожидаемое выписывается руками.
  const int64_t heads = 2;
  const int64_t head_stride = 8;
  const int64_t rotary_dim = 4;
  std::vector<float> values;
  for (int64_t row = 0; row < heads * head_stride; ++row) {
    values.push_back(static_cast<float>(row));
  }
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({heads * head_stride, 1}), values);

  const llm::Tensor ours =
      llm::serialize::halves_to_pairs(input, heads, head_stride, rotary_dim);

  // Голова 0: их 0,1,2,3 -> наши 0,2,1,3; строки 4..7 на месте.
  const double expected[16] = {0, 2,  1, 3,  4,  5,  6,  7,
                               8, 10, 9, 11, 12, 13, 14, 15};
  for (int64_t row = 0; row < heads * head_stride; ++row) {
    LLM_EXPECT_NEAR(ours(row, 0), expected[row], 0.0);
  }

  // Обратимость: без копирования хвоста обратный проход вернул бы мусор, а не
  // исходное.
  const llm::Tensor back =
      llm::serialize::pairs_to_halves(ours, heads, head_stride, rotary_dim);
  for (int64_t row = 0; row < heads * head_stride; ++row) {
    LLM_CHECK_EQ(back(row, 0), input(row, 0));
  }
}

LLM_TEST(Hf, ChannelPermutationRefusesRotaryDimBeyondHeadStride) {
  const llm::Tensor input = llm::Tensor::zeros(llm::Shape({8, 2}));
  // Поворачивать больше, чем есть в голове, нечего.
  LLM_EXPECT_THROWS(llm::serialize::halves_to_pairs(input, 2, 4, 6));
  LLM_EXPECT_THROWS(llm::serialize::pairs_to_halves(input, 2, 4, 6));
  // Нечётное число поворачиваемых — та же ловушка, что и у нечётной головы.
  LLM_EXPECT_THROWS(llm::serialize::halves_to_pairs(input, 2, 4, 3));
}

LLM_TEST(Hf, ChannelPermutationMakesOurRopeAgreeWithSplitHalves) {
  // Решающая проверка: ради чего перестановка вообще существует.
  //
  // У нас пары соседние, у transformers — (i, i + rd/2). Перестановка верна
  // тогда и только тогда, когда наш поворот переставленного вектора совпадает
  // с переставленным результатом ИХ поворота. Их соглашение здесь выписано
  // независимо, по формуле, а не вызовом нашего же кода — иначе проверка
  // сверяла бы реализацию с собой.
  //
  // Формула взята из modeling_qwen3_5.py: rotate_half делит первые rd каналов
  // на половинки и даёт (-x2, x1), а косинус с синусом продублированы, то есть
  // у каналов i и i + rd/2 угол один и тот же.
  const int64_t head_dim = 8;
  const int64_t rotary_dim = 4;
  const int64_t position = 3;
  const float theta = 10000.0f;
  const int64_t half = rotary_dim / 2;

  std::vector<float> source;
  for (int64_t i = 0; i < head_dim; ++i) {
    source.push_back(static_cast<float>(1 + i) * 0.37f - 1.1f);
  }

  // Их поворот, своими руками.
  std::vector<float> theirs(static_cast<std::size_t>(head_dim));
  for (int64_t i = 0; i < half; ++i) {
    const double frequency = std::pow(
        static_cast<double>(theta),
        -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
    const double angle = static_cast<double>(position) * frequency;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double x1 = source[static_cast<std::size_t>(i)];
    const double x2 = source[static_cast<std::size_t>(i + half)];
    theirs[static_cast<std::size_t>(i)] =
        static_cast<float>(x1 * cosine - x2 * sine);
    theirs[static_cast<std::size_t>(i + half)] =
        static_cast<float>(x2 * cosine + x1 * sine);
  }
  for (int64_t i = rotary_dim; i < head_dim; ++i) {
    theirs[static_cast<std::size_t>(i)] = source[static_cast<std::size_t>(i)];
  }

  // Переставляем вход и их результат в нашу раскладку.
  const llm::Tensor source_column =
      llm::Tensor::from_values(llm::Shape({head_dim, 1}), source);
  const llm::Tensor theirs_column =
      llm::Tensor::from_values(llm::Shape({head_dim, 1}), theirs);
  const llm::Tensor ours_input =
      llm::serialize::halves_to_pairs(source_column, 1, head_dim, rotary_dim);
  const llm::Tensor expected =
      llm::serialize::halves_to_pairs(theirs_column, 1, head_dim, rotary_dim);

  // Наш поворот: форма (позиция, канал), одна позиция со сдвигом.
  llm::Tensor query = llm::Tensor::uninitialized(llm::Shape({1, head_dim}));
  for (int64_t i = 0; i < head_dim; ++i) {
    query(0, i) = ours_input(i, 0);
  }
  const llm::Tensor rotated =
      llm::ops::rope(query, position, theta, rotary_dim);

  for (int64_t i = 0; i < head_dim; ++i) {
    LLM_EXPECT_NEAR(rotated(0, i), expected(i, 0), 1e-6);
  }

  // Непустота: поворот обязан что-то изменить, иначе совпали бы два входа.
  bool rotation_matters = false;
  for (int64_t i = 0; i < rotary_dim; ++i) {
    if (std::fabs(rotated(0, i) - ours_input(i, 0)) > 1e-4f) {
      rotation_matters = true;
    }
  }
  LLM_CHECK_MSG(rotation_matters, "поворот ничего не изменил — сверять нечего");
}

LLM_TEST(Hf, ReadsRealisticConfig) {
  const HfConfig config =
      llm::serialize::parse_hf_config(kSmolConfig, "SmolLM2-135M", 512);
  LLM_CHECK_EQ(config.model.vocab_size, static_cast<int64_t>(49152));
  LLM_CHECK_EQ(config.model.d_model, static_cast<int64_t>(576));
  LLM_CHECK_EQ(config.model.n_layers, static_cast<int64_t>(30));
  LLM_CHECK_EQ(config.model.n_heads, static_cast<int64_t>(9));
  LLM_CHECK_EQ(config.model.n_kv_heads, static_cast<int64_t>(3));
  LLM_CHECK_EQ(config.model.ffn_hidden, static_cast<int64_t>(1536));
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(64));
  LLM_CHECK(config.tie_embeddings);
  LLM_CHECK_EQ(config.architecture, std::string("LlamaForCausalLM"));
  LLM_EXPECT_NEAR(config.model.rope_theta, 10000.0, 1e-6);
  LLM_EXPECT_NEAR(config.model.norm_eps, 1e-5, 1e-12);

  // Окно берём своё: max_position_embeddings у модели 8192, а маска и кэш у
  // нас растут квадратом длины.
  LLM_CHECK_EQ(config.model.max_seq_len, static_cast<int64_t>(512));
}

LLM_TEST(Hf, RejectsWhatWeCannotRepresent) {
  const auto with = [](const std::string& extra) {
    return std::string(
               "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":1,\"intermediate_size\":16,"
               "\"rms_norm_eps\":1e-5") +
           extra + "}";
  };
  // Здоровый случай читается.
  llm::serialize::parse_hf_config(with(""), "проба", 8);

  // Свободные члены: веса остались бы правильными, а ответы — нет.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"attention_bias\":true"), "п", 8));
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with(",\"mlp_bias\":true"), "п", 8));

  // Другая активация — другой FFN.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"hidden_act\":\"gelu\""), "п", 8));

  // Растяжение позиций молча меняет поведение на длинном входе.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}"), "п", 8));

  // Модель уже в нашей раскладке каналов — перестановка её испортит.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_interleaved\":true"), "п", 8));

  // Незнакомое поле: оно может менять вычисление, и пропустить его нельзя.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"sliding_window\":4096"), "п", 8));

  // Не Llama.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5}",
      "п", 8));

  // Несовместимая арифметика формы.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":9,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5}",
      "п", 8));
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with(",\"head_dim\":16"), "п", 8));
}

LLM_TEST(Hf, GeneratedConfigIsReadBack) {
  // Наш config.json обязан читаться нашим же разбором: иначе круговая
  // проверка ниже проверяла бы не то, что нужно.
  const llm::nn::ModelConfig source = small_llama();
  const HfConfig parsed = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(source), "своё", source.max_seq_len);

  LLM_CHECK_EQ(parsed.model.vocab_size, source.vocab_size);
  LLM_CHECK_EQ(parsed.model.d_model, source.d_model);
  LLM_CHECK_EQ(parsed.model.n_layers, source.n_layers);
  LLM_CHECK_EQ(parsed.model.n_heads, source.n_heads);
  LLM_CHECK_EQ(parsed.model.n_kv_heads, source.n_kv_heads);
  LLM_CHECK_EQ(parsed.model.ffn_hidden, source.ffn_hidden);
  LLM_CHECK(parsed.model == source);

  // Дробные поля обязаны возвращаться тем же числом, а не похожим. Шести
  // значащих цифр — точности ostream по умолчанию — для theta = 1234567 уже
  // не хватает: получилось бы 1.23457e+06, то есть 1234570. Расхождение в
  // theta даёт работающую модель с неправильными ответами.
  llm::nn::ModelConfig awkward = source;
  awkward.rope_theta = 1234567.0f;
  awkward.norm_eps = 1.2345678e-5f;
  const HfConfig read_back = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(awkward), "своё", awkward.max_seq_len);
  LLM_CHECK(read_back.model.rope_theta == awkward.rope_theta);
  LLM_CHECK(read_back.model.norm_eps == awkward.norm_eps);
}

LLM_TEST(Hf, WeightsSurviveRoundTripThroughForeignLayout) {
  // Сквозная проверка: модель записывается в чужой раскладке со всеми
  // преобразованиями, читается обратно и обязана дать те же логиты.
  //
  // Чего эта проверка не доказывает: что мы правильно поняли transformers.
  // Прямое и обратное преобразования взаимно обратны, поэтому общая ошибка
  // в них сократилась бы. За соглашение отвечает отдельный тест выше, где
  // поворот половинками написан по формуле.
  const llm::nn::ModelConfig config = small_llama();
  llm::nn::Model source(config, 4242);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "/tmp/llm_hf_roundtrip.safetensors";
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  llm::serialize::write_safetensors(path, exported);

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);

  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  LLM_CHECK_EQ(before.numel(), after.numel());
  for (int64_t i = 0; i < before.numel(); ++i) {
    // Побитово: перекладывание весов не считает ничего, поэтому любое
    // расхождение означает ошибку, а не потерю точности.
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, RoundTripCatchesForgottenTransposition) {
  // Проверка самой проверки: если бы транспонирование где-то потерялось,
  // сквозной тест обязан это заметить. Подменяем одну матрицу на её
  // транспонированную копию и убеждаемся, что логиты разошлись.
  //
  // Матрица выбрана квадратная (выходная проекция внимания): именно на такой
  // сверка размеров молчит, и поймать ошибку может только сравнение чисел.
  llm::nn::ModelConfig config = small_llama();
  llm::nn::Model source(config, 99);

  const std::vector<int32_t> ids = {2, 4, 6, 8};
  const llm::Tensor before = source.forward(ids, 1, 4).value().contiguous();

  std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  bool patched = false;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "model.layers.0.self_attn.o_proj.weight") {
      const llm::Tensor& value = exported[i].value;
      LLM_CHECK_EQ(value.dim(0), value.dim(1));
      llm::Tensor swapped =
          llm::Tensor::uninitialized(llm::Shape({value.dim(0), value.dim(1)}));
      for (int64_t row = 0; row < value.dim(0); ++row) {
        for (int64_t column = 0; column < value.dim(1); ++column) {
          swapped(row, column) = value(column, row);
        }
      }
      exported[i].value = swapped;
      patched = true;
    }
  }
  LLM_CHECK(patched);

  const std::string path = "/tmp/llm_hf_roundtrip_broken.safetensors";
  llm::serialize::write_safetensors(path, exported);

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);
  llm::serialize::import_hf_weights(SafeTensors::load(path), read, &restored);

  const llm::Tensor after = restored.forward(ids, 1, 4).value().contiguous();
  bool differs = false;
  for (int64_t i = 0; i < before.numel(); ++i) {
    if (before.data()[i] != after.data()[i]) {
      differs = true;
    }
  }
  LLM_CHECK_MSG(differs,
                "подменённая матрица не изменила логиты — значит сквозная "
                "проверка ничего не проверяет");
  std::remove(path.c_str());
}

// Данные начинаются со смещения, кратного восьми.
//
// Наш читатель к этому безразличен: он берёт данные по смещению от конца
// заголовка и копирует их. Но файл, который мы называем safetensors, читают и
// другие, а тот, кто отображает его в память, обращается к массиву float
// прямо в отображении — и на невыровненном начале спотыкается.
//
// Проверяется здесь именно наше поведение, а не совпадение с чужой
// реализацией: её исходник не читался, и утверждать о ней что-либо было бы
// нечестно. Проверяется и то, что дополнение остаётся пробелами, а заголовок
// после них по-прежнему разбирается нами.
LLM_TEST(Hf, WrittenSafetensorsHeaderIsAligned) {
  const llm::nn::ModelConfig config = small_llama();
  llm::nn::Model model(config, 77);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&model);

  const std::string path = "test_hf_alignment.safetensors";
  llm::serialize::write_safetensors(path, exported);

  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK(file.good());
  unsigned char length_bytes[8];
  file.read(reinterpret_cast<char*>(length_bytes), 8);
  LLM_CHECK_EQ(file.gcount(), static_cast<std::streamsize>(8));
  std::uint64_t header_length = 0;
  for (int i = 7; i >= 0; --i) {
    header_length = (header_length << 8) | length_bytes[i];
  }
  LLM_CHECK_MSG((8 + header_length) % 8 == 0, "данные начинаются с байта "
                                                  << 8 + header_length
                                                  << " — не кратно восьми");

  // Дополнение — пробелы, и заголовок после них остаётся разбираемым.
  std::string header(static_cast<std::size_t>(header_length), '\0');
  file.read(&header[0], static_cast<std::streamsize>(header_length));
  LLM_CHECK_EQ(header.front(), '{');
  std::size_t last = header.size();
  while (last > 0 && header[last - 1] == ' ') {
    --last;
  }
  LLM_CHECK_EQ(header[last - 1], '}');
  LLM_CHECK_MSG(header.size() - last < 8, "дополнение длиннее семи байт");
  file.close();

  // И файл по-прежнему читается нами целиком.
  const SafeTensors reread = SafeTensors::load(path);
  LLM_CHECK_EQ(reread.size(), exported.size());
  std::remove(path.c_str());
}

// Перестановка каналов требует чётной размерности головы.
//
// При нечётной половина округляется вниз, последний канал головы не
// записывается ни разу, и в результате остаётся неинициализированная память:
// веса выглядят правдоподобно, а одна строка на голову — мусор.
LLM_TEST(Hf, ChannelPermutationRefusesOddHeadDim) {
  llm::Tensor input = llm::Tensor::zeros(llm::Shape({6, 2}));
  LLM_EXPECT_THROWS(llm::serialize::halves_to_pairs(input, 2, 3, 3));
  LLM_EXPECT_THROWS(llm::serialize::pairs_to_halves(input, 2, 3, 3));
  LLM_EXPECT_THROWS(llm::serialize::halves_to_pairs(input, 6, 1, 1));

  // Чётная проходит и остаётся обратимой.
  for (int64_t i = 0; i < input.numel(); ++i) {
    input.data()[i] = static_cast<float>(i);
  }
  const llm::Tensor there = llm::serialize::halves_to_pairs(input, 3, 2, 2);
  const llm::Tensor back = llm::serialize::pairs_to_halves(there, 3, 2, 2);
  for (int64_t i = 0; i < input.numel(); ++i) {
    LLM_CHECK_EQ(back.data()[i], input.data()[i]);
  }
}

// Чтение чужой раскладки отказывается от наших развилок так же, как запись.
//
// Перестановка каналов запросов и ключей осмысленна только при RoPE. Модель с
// обучаемыми позициями прочиталась бы: все имена весов на месте, все размеры
// сходятся, — и получила бы переставленные ни за чем запросы с ключами и
// случайную таблицу позиций. Ни одна проверка размеров этого не заметит.
LLM_TEST(Hf, ImportRefusesModelsWithOurOwnBranches) {
  const llm::nn::ModelConfig plain = small_llama();
  llm::nn::Model source(plain, 4242);
  const std::string path = "test_hf_branches.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  const SafeTensors file = SafeTensors::load(path);
  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(plain), "своё", plain.max_seq_len);

  llm::nn::ModelConfig learned = plain;
  learned.position = llm::nn::PositionKind::kLearned;
  learned.validate();
  llm::nn::Model other(learned, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &other));

  llm::nn::ModelConfig post = plain;
  post.post_norm = true;
  post.validate();
  llm::nn::Model third(post, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &third));

  // А обычная по-прежнему читается.
  llm::nn::Model restored(read.model, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  std::remove(path.c_str());
}

namespace {

// Список видов слоёв в их записи. Собирается здесь, а не выписывается
// строкой: у Qwen3.5 слоёв тридцать два, и выписанный список читать нельзя.
//
// Правило взято из их __post_init__ (configuration_qwen3_5.py:113):
// "linear_attention" if bool((i + 1) % interval) else "full_attention" — то
// есть полным оказывается последний слой каждой группы.
std::string layer_types_json(int64_t layers, int64_t interval) {
  std::string out = "[";
  for (int64_t i = 0; i < layers; ++i) {
    const bool full = (i + 1) % interval == 0;
    out += i == 0 ? "" : ",";
    out += full ? "\"full_attention\"" : "\"linear_attention\"";
  }
  return out + "]";
}

// Конфигурация Qwen3.5 по их же значениям по умолчанию
// (configuration_qwen3_5.py:81-104). Числа настоящие: на них видно, что
// размерности линейного внимания со размерностями обычного никак не связаны.
std::string qwen_config_with_types(const std::string& types, int64_t layers,
                                   const std::string& extra) {
  std::string out = std::string("{") +
                    "\"architectures\":[\"Qwen3_5ForCausalLM\"],"
                    "\"model_type\":\"qwen3_5_text\","
                    "\"vocab_size\":248320,"
                    "\"hidden_size\":4096,"
                    "\"intermediate_size\":12288,"
                    "\"num_attention_heads\":16,"
                    "\"num_key_value_heads\":4,"
                    "\"head_dim\":256,"
                    "\"hidden_act\":\"silu\","
                    "\"rms_norm_eps\":1e-06,"
                    "\"attention_bias\":false,"
                    "\"tie_word_embeddings\":false,"
                    "\"linear_conv_kernel_dim\":4,"
                    "\"linear_key_head_dim\":128,"
                    "\"linear_value_head_dim\":128,"
                    "\"linear_num_key_heads\":16,"
                    "\"linear_num_value_heads\":32,"
                    "\"rope_parameters\":{\"rope_type\":\"default\","
                    "\"rope_theta\":10000000.0,"
                    "\"partial_rotary_factor\":0.25},";
  std::ostringstream tail;
  tail << "\"num_hidden_layers\":" << layers << ","
       << "\"layer_types\":" << types;
  return out + tail.str() + extra + "}";
}

// Тот же файл с периодической схемой слоёв. Отдельно от предыдущего, потому
// что подставить второй layer_types нельзя: ключ в объекте окажется дважды, и
// разбор возьмёт первый — первая версия этого теста так и прошла молча.
std::string qwen_config(const std::string& extra, int64_t layers = 32,
                        int64_t interval = 4) {
  return qwen_config_with_types(layer_types_json(layers, interval), layers,
                                extra);
}

}  // namespace

LLM_TEST(Hf, ReadsQwen35Config) {
  const HfConfig config =
      llm::serialize::parse_hf_config(qwen_config(""), "Qwen3.5", 4096);

  LLM_CHECK_EQ(config.model.vocab_size, static_cast<int64_t>(248320));
  LLM_CHECK_EQ(config.model.d_model, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(config.model.n_layers, static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.model.n_heads, static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.model.n_kv_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK(!config.tie_embeddings);
  LLM_EXPECT_NEAR(config.model.rope_theta, 10000000.0, 1.0);

  // Развилки, которых в файле нет вовсе: они следуют из семейства.
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(config.model.zero_centered_norm);
  LLM_CHECK(config.model.attention_output_gate);

  // Частичный поворот: четверть от 256 — это 64 координаты.
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(64));

  // Схема слоёв: период четыре.
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(4));

  // Размерности линейного внимания свои и к обычным не сводятся: голов
  // значений вдвое больше голов ключей, а размерность головы вдвое меньше,
  // чем у полного внимания.
  LLM_CHECK_EQ(config.model.linear_k_heads(), static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.model.linear_v_heads(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.model.linear_k_head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.model.linear_v_head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.model.linear_conv_kernel, static_cast<int64_t>(4));

  // Прочитанная конфигурация обязана быть пригодной: проверка формы — это
  // ровно то, что отличает «разобрали поля» от «получили модель».
  config.model.validate();
}

LLM_TEST(Hf, Qwen35LayerSchemeAgreesWithTheirListLayerByLayer) {
  // Главная проверка схемы. Их запись — список по слоям, наша — период, и
  // перевод обязан совпадать на КАЖДОМ слое. Ошибка здесь не падает: линейные
  // и полные слои поменяются местами, веса встанут на чужие слои, и модель
  // заработает, считая не то.
  //
  // Периоды берутся разные, в том числе такие, где последняя группа неполная.
  const int64_t schemes[][2] = {{32, 4}, {12, 3}, {10, 2}, {7, 3}, {9, 4}};
  for (std::size_t s = 0; s < sizeof(schemes) / sizeof(schemes[0]); ++s) {
    const int64_t layers = schemes[s][0];
    const int64_t interval = schemes[s][1];
    std::ostringstream where;
    where << "слоёв " << layers << ", период " << interval;
    const HfConfig config = llm::serialize::parse_hf_config(
        qwen_config("", layers, interval), where.str(), 1024);
    LLM_CHECK_EQ(config.model.full_attention_period, interval);

    int64_t linear_seen = 0;
    for (int64_t layer = 0; layer < layers; ++layer) {
      const bool full_theirs = (layer + 1) % interval == 0;
      const bool full_ours =
          config.model.layer_kind(layer) == llm::nn::LayerKind::kAttention;
      LLM_CHECK_MSG(full_theirs == full_ours,
                    where.str() << ": слой " << layer << " у них "
                                << (full_theirs ? "полный" : "линейный")
                                << ", а у нас наоборот");
      if (!full_ours) {
        ++linear_seen;
      }
    }
    // Сторож непустоты: схема без линейных слоёв сверяла бы только полные.
    LLM_CHECK_MSG(linear_seen > 0, where.str() << ": линейных слоёв не вышло");
  }
}

LLM_TEST(Hf, Qwen35RefusesLayerSchemeThatIsNotAPeriod) {
  // Схема «последний слой принудительно полный» (так у Gemma 4) одним
  // периодом не выражается. Подогнать её молча нельзя: период описал бы
  // другой набор слоёв.
  const auto with_types = [](const std::string& types, int64_t layers) {
    return qwen_config_with_types(types, layers, "");
  };

  // Этот список периоду РОВНО соответствует — он и должен читаться. Это же
  // сторож непустоты: без него все отказы ниже могли бы срабатывать по любой
  // причине, в том числе по ошибке в самом помощнике.
  const std::string periodic =
      "[\"linear_attention\",\"linear_attention\",\"linear_attention\","
      "\"full_attention\",\"linear_attention\",\"linear_attention\","
      "\"linear_attention\",\"full_attention\"]";
  llm::serialize::parse_hf_config(with_types(periodic, 8), "п", 512);

  // А этот нет: полный слой стоит ещё и предпоследним.
  const std::string forced =
      "[\"linear_attention\",\"linear_attention\",\"linear_attention\","
      "\"full_attention\",\"linear_attention\",\"linear_attention\","
      "\"full_attention\",\"full_attention\"]";
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_types(forced, 8), "п", 512));

  // Длина списка обязана совпадать с числом слоёв.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_types("[\"linear_attention\",\"full_attention\"]", 8), "п", 512));

  // Незнакомый вид слоя: у нас их всего два.
  const std::string alien =
      "[\"linear_attention\",\"linear_attention\",\"sliding_attention\","
      "\"full_attention\"]";
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_types(alien, 4), "п", 512));

  // Все слои полные — это «линейных нет», то есть период ноль.
  const HfConfig all_full = llm::serialize::parse_hf_config(
      with_types("[\"full_attention\",\"full_attention\"]", 2), "п", 512);
  LLM_CHECK_EQ(all_full.model.full_attention_period, static_cast<int64_t>(0));

  // Все слои линейные наша схема не выражает: полным у нас всегда оказывается
  // последний слой группы.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_types("[\"linear_attention\",\"linear_attention\"]", 2), "п", 512));
}

LLM_TEST(Hf, RefusesMultimodalQwen) {
  // Многомодальный выпуск: текстовая часть лежит в text_config, веса названы
  // с приставкой model.language_model., и рядом зрительная башня, которой у
  // нас нет. Прочитать такое молча значило бы выдать за модель её половину.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":"
      "\"qwen3_5_text\"},\"vision_config\":{}}",
      "п", 512));
}

LLM_TEST(Hf, RopeParametersAreReadWhereverTheyLie) {
  // Их разбор переносит верхние rope_theta и partial_rotary_factor внутрь
  // rope_parameters (modeling_rope_utils.py:823), поэтому в файлах
  // встречаются оба вида записи, и читаться должны оба одинаково.
  const std::string nested =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"rope_parameters\":{\"rope_theta\":500000.0}}";
  const std::string flat =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0}";
  const HfConfig from_nested =
      llm::serialize::parse_hf_config(nested, "вложенный", 64);
  const HfConfig from_flat =
      llm::serialize::parse_hf_config(flat, "плоский", 64);
  LLM_CHECK(from_nested.model.rope_theta == from_flat.model.rope_theta);
  // Сторож непустоты: сверка значений по умолчанию друг с другом прошла бы
  // при любой поломке чтения.
  LLM_EXPECT_NEAR(from_nested.model.rope_theta, 500000.0, 1.0);

  // Внутри rope_parameters порядок тот же, что снаружи: незнакомое поле
  // останавливает загрузку. Растяжение позиций живёт именно здесь.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"rope_parameters\":{\"rope_theta\":1e4,"
      "\"factor\":8.0}}",
      "п", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"rope_parameters\":{\"rope_type\":\"yarn\"}}",
      "п", 64));
}

LLM_TEST(Hf, PartialRotaryFactorMustGiveAnEvenWholeCount) {
  const auto with_factor = [](const char* factor) {
    return std::string(
               "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":"
               "32,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":1,\"intermediate_size\":16,"
               "\"rms_norm_eps\":1e-5,\"partial_rotary_factor\":") +
           factor + "}";
  };
  // Размерность головы 16. Четверть — это 4 координаты.
  const HfConfig quarter =
      llm::serialize::parse_hf_config(with_factor("0.25"), "п", 64);
  LLM_CHECK_EQ(quarter.model.rope_rotary_dim, static_cast<int64_t>(4));

  // Полный поворот записывается нулём, а не числом координат: у поля одно
  // сигнальное значение для «всей головы».
  const HfConfig whole =
      llm::serialize::parse_hf_config(with_factor("1.0"), "п", 64);
  LLM_CHECK_EQ(whole.model.rope_rotary_dim, static_cast<int64_t>(0));

  // Нечётное число координат: поворот идёт парами, и половина при делении
  // округлилась бы вниз.
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_factor("0.1875"), "п", 64));
  // Нецелое число координат.
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_factor("0.3"), "п", 64));
  // Вне (0, 1].
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_factor("0.0"), "п", 64));
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with_factor("1.5"), "п", 64));
}

LLM_TEST(Hf, LlamaConfigRefusesFieldsOfAnotherFamily) {
  // Поля линейного внимания у модели, объявившей себя Llama, означают, что
  // она не Llama. Отметка «поле прочитано» ставится по ходу и зависит от
  // семейства — ровно затем, чтобы такое не прошло молча.
  const std::string alien =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"linear_num_key_heads\":4}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(alien, "п", 64));

  // И наоборот: у Qwen3.5 эти поля читаются, то есть дело именно в семействе,
  // а не в самом имени поля.
  llm::serialize::parse_hf_config(qwen_config("", 8, 4), "п", 512);
}

LLM_TEST(Hf, Qwen35DefaultsComeFromTheirClass) {
  // Файл, где опущено всё, что у них имеет значение по умолчанию. Такие поля
  // приходится подставлять, и подставляются ИХ числа, прочитанные в их
  // исходнике, а не придуманные: период четыре и доля поворота четверть из
  // __post_init__ (configuration_qwen3_5.py:110 и 113), размерности линейного
  // внимания из объявления класса (100-104).
  //
  // Проверка нужна именно потому, что эти значения нигде больше не всплывают:
  // в файле их нет, и ошибка в них прошла бы молча.
  const HfConfig config = llm::serialize::parse_hf_config(
      "{\"model_type\":\"qwen3_5_text\",\"vocab_size\":1024,"
      "\"hidden_size\":512,\"num_hidden_layers\":8,"
      "\"num_attention_heads\":4,\"num_key_value_heads\":2,"
      "\"intermediate_size\":1024,\"rms_norm_eps\":1e-6}",
      "без значений по умолчанию", 512);

  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(4));
  // Размерность головы 128, четверть от неё — 32.
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.model.linear_k_heads(), static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.model.linear_v_heads(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.model.linear_k_head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.model.linear_v_head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.model.linear_conv_kernel, static_cast<int64_t>(4));
  // Основание поворота: у Llama и Qwen3.5 одно и то же значение по умолчанию.
  LLM_EXPECT_NEAR(config.model.rope_theta, 10000.0, 1e-3);
  // Эмбеддинги у Qwen3.5 по умолчанию НЕ связаны.
  LLM_CHECK(!config.tie_embeddings);
}
