// Чтение чужих моделей: config.json, раскладка весов, соглашения.
//
// Главное здесь — не то, что файл читается, а то, что читается правильно.
// Расхождения между нашей реализацией и transformers таковы, что неправильно
// прочитанная модель работает и выдаёт связный текст, просто не тот. Поэтому
// каждое соглашение проверяется отдельно, а не только сквозным прогоном.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "ops/rope.h"
#include "serialize/checkpoint.h"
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

  // Растяжение позиций раньше отвергалось целиком, а теперь читается: три
  // приёма из шести. Проверка оставлена здесь же, но с обратным смыслом —
  // линейное растяжение обязано ПРОЧИТАТЬСЯ, причём под прежним именем поля и
  // с прежним ключом type вместо rope_type.
  {
    const HfConfig stretched = llm::serialize::parse_hf_config(
        with(",\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}"), "п", 8);
    LLM_CHECK(stretched.model.rope_scaling == llm::ops::RopeScaling::kLinear);
    LLM_EXPECT_NEAR(stretched.model.rope_scaling_factor, 2.0, 1e-9);
  }
  // А приёмы, которых у нас нет, называются по отдельности.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"rope_type\":\"dynamic\",\"factor\":2.0}"), "п",
      8));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"rope_type\":\"longrope\",\"factor\":2.0}"),
      "п", 8));

  // Модель уже в нашей раскладке каналов — перестановка её испортит.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_interleaved\":true"), "п", 8));

  // Незнакомое поле: оно может менять вычисление, и пропустить его нельзя.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"sliding_window\":4096"), "п", 8));

  // Незнакомое семейство. Прежде здесь стоял qwen2 — он теперь читается,
  // поэтому взято другое: у Gemma нормировка умножает на (1 + вес), и
  // прочитать её как Llama значило бы получить связный мусор.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma2\",\"vocab_size\":32,\"hidden_size\":8,"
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
  // head_dim, не равный делению, теперь ЧИТАЕТСЯ: у них это самостоятельное
  // поле, и у Llama тоже (configuration_llama.py:83, 86-87). Прежде здесь
  // стоял отказ — он был верен, пока размерность головы выводилась делением и
  // представить иную было нечем.
  const HfConfig wide =
      llm::serialize::parse_hf_config(with(",\"head_dim\":16"), "п", 8);
  LLM_CHECK_EQ(wide.model.head_dim(), static_cast<int64_t>(16));
  LLM_CHECK_EQ(wide.model.attention_head_dim, static_cast<int64_t>(16));
  // А совпадающий с делением оставляет поле нулевым: у него одно сигнальное
  // значение для «вывести делением».
  const HfConfig plain =
      llm::serialize::parse_hf_config(with(",\"head_dim\":4"), "п", 8);
  LLM_CHECK_EQ(plain.model.head_dim(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(plain.model.attention_head_dim, static_cast<int64_t>(0));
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

namespace {

// Маленькая модель в раскладке Qwen3.5: все три развилки семейства, гибридный
// стек и частичный поворот сразу. Числа взяты малыми, но НЕ равными друг
// другу: у голов значений линейного внимания своя размерность, у ключей своя,
// и равные числа скрыли бы путаницу между ними.
llm::nn::ModelConfig small_qwen() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;  // размерность головы 6
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = false;  // у Qwen3.5 эмбеддинги не связаны
  config.qk_norm = true;
  config.zero_centered_norm = true;
  config.attention_output_gate = true;
  config.full_attention_period = 2;
  config.rope_rotary_dim = 4;
  config.linear_key_heads = 2;
  config.linear_value_heads = 4;
  config.linear_key_head_dim = 4;
  config.linear_value_head_dim = 6;
  config.linear_conv_kernel = 4;
  return config;
}

// Заполняет ВСЕ параметры разными числами.
//
// Без этого круговая проверка молчала бы на целом классе ошибок. У свежей
// модели веса нормировок постоянны: нули у нормировки с нулевым центром,
// единицы у вентильной, единицы у сдвига под softplus. Перестановка
// постоянного вектора — он же сам, умножение на постоянный вес не зависит от
// порядка каналов, и забытая перестановка веса нормировки запросов прошла бы
// незамеченной.
void scatter_parameters(llm::nn::Model* model, std::uint32_t seed) {
  std::vector<llm::nn::NamedParameter> all = model->parameters();
  std::uint32_t state = seed;
  int64_t touched = 0;
  for (std::size_t i = 0; i < all.size(); ++i) {
    llm::Tensor& value = all[i].value->value();
    for (int64_t j = 0; j < value.numel(); ++j) {
      state = state * 1664525u + 1013904223u;
      value.data()[j] = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
      ++touched;
    }
  }
  LLM_CHECK_MSG(
      touched == model->parameter_count(),
      "заполнено " << touched << " весов из " << model->parameter_count());
}

}  // namespace

LLM_TEST(Hf, GeneratedQwenConfigIsReadBack) {
  // Наше описание модели в раскладке Qwen3.5 обязано читаться нашим же
  // разбором, и читаться В ТУ ЖЕ конфигурацию целиком, а не по выбранным
  // полям: сравнение целиком ловит и то поле, о котором забыли подумать.
  const llm::nn::ModelConfig source = small_qwen();
  const HfConfig parsed = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(source), "своё", source.max_seq_len);
  LLM_CHECK(parsed.model == source);
  LLM_CHECK(!parsed.tie_embeddings);
  LLM_CHECK_EQ(parsed.architecture, std::string("Qwen3_5ForCausalLM"));

  // Доля поворота записывается дробью и обязана вернуться тем же числом
  // координат: 4 из 6 — это две трети, и шести значащих цифр для неё мало.
  LLM_CHECK_EQ(parsed.model.rope_rotary_dim, static_cast<int64_t>(4));
}

LLM_TEST(Hf, QwenWeightsSurviveRoundTripThroughForeignLayout) {
  // Сквозная проверка для гибридной модели: записывается в чужой раскладке со
  // всеми преобразованиями, читается обратно и обязана дать те же логиты
  // побитово.
  //
  // Перекладывание весов ничего не считает, поэтому допуска здесь нет: любое
  // расхождение — ошибка, а не потеря точности.
  const llm::nn::ModelConfig config = small_qwen();
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 90210);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "/tmp/llm_hf_qwen_roundtrip.safetensors";
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  llm::serialize::write_safetensors(path, exported);

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);

  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  // Ни одного тензора мимо: у гибридной модели два набора имён, и тензор,
  // оставшийся неиспользованным, означал бы, что один из наборов неполон.
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  LLM_CHECK_EQ(before.numel(), after.numel());
  // Сторож непустоты: логиты постоянной моделью сверялись бы сами с собой.
  float spread = 0.0f;
  for (int64_t i = 1; i < before.numel(); ++i) {
    spread = std::max(spread, std::fabs(before.data()[i] - before.data()[0]));
  }
  LLM_CHECK_MSG(spread > 1e-3f, "логиты почти одинаковы (" << spread
                                                           << "): сверять "
                                                              "нечего");
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, ForeignLayoutRefusesMixedBranches) {
  // Три развилки семейства в чужом файле не записаны и следуют из model_type
  // все сразу. Значит смесь записать нельзя: прочитав такой файл, мы получили
  // бы не ту модель, которую записывали, и круговая проверка этого не
  // заметила бы — она сверяет нашу запись с нашим же чтением.
  llm::nn::ModelConfig mixed = small_qwen();
  mixed.attention_output_gate = false;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(mixed));

  llm::nn::ModelConfig no_qk = small_qwen();
  no_qk.qk_norm = false;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(no_qk));

  // Линейные слои без остальных развилок — тоже смесь: у Llama линейных
  // слоёв не бывает вовсе.
  llm::nn::ModelConfig only_linear = small_llama();
  only_linear.full_attention_period = 2;
  only_linear.linear_key_heads = 2;
  only_linear.linear_value_heads = 4;
  only_linear.linear_key_head_dim = 4;
  only_linear.linear_value_head_dim = 6;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(only_linear));

  // Сторож непустоты: сама по себе конфигурация Qwen3.5 обязана проходить,
  // иначе отказы выше ничего не значили бы.
  llm::serialize::hf_config_json(small_qwen());
}

LLM_TEST(Hf, ImportRefusesConfigOfAnotherShape) {
  // Модель и описание обязаны совпадать не только размерами, но и развилками.
  // Модель без вентиля и описание с вентилем совпадут по всем размерам, кроме
  // ширины проекции запросов, — а именно её сверка размеров и не касается.
  const llm::nn::ModelConfig config = small_qwen();
  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);

  llm::nn::ModelConfig other = config;
  other.rope_rotary_dim = 0;  // полный поворот вместо частичного
  llm::nn::Model wrong(other, 1);

  const std::string path = "/tmp/llm_hf_qwen_shape.safetensors";
  llm::nn::Model source(config, 4242);
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  const SafeTensors file = SafeTensors::load(path);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &wrong));

  // Сторож непустоты: та же модель с тем же описанием читается.
  llm::nn::Model right(read.model, 1);
  llm::serialize::import_hf_weights(file, read, &right);
  std::remove(path.c_str());
}

namespace {

llm::Tensor transposed_here(const llm::Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  llm::Tensor out =
      llm::Tensor::uninitialized(llm::Shape({input.dim(1), input.dim(0)}));
  for (int64_t row = 0; row < input.dim(0); ++row) {
    for (int64_t column = 0; column < input.dim(1); ++column) {
      out(column, row) = input(row, column);
    }
  }
  return out;
}

llm::Tensor parameter_by_name(llm::nn::Model* model, const std::string& name) {
  std::vector<llm::nn::NamedParameter> all = model->parameters();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].name == name) {
      return all[i].value->value().contiguous();
    }
  }
  LLM_CHECK_MSG(false, "в модели нет параметра " << name);
  return llm::Tensor();
}

llm::Tensor tensor_by_name(const std::vector<NamedTensor>& tensors,
                           const std::string& name) {
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i].name == name) {
      return tensors[i].value;
    }
  }
  LLM_CHECK_MSG(false, "в записанном наборе нет тензора " << name);
  return llm::Tensor();
}

bool same_bits(const llm::Tensor& a, const llm::Tensor& b) {
  if (!(a.shape() == b.shape())) {
    return false;
  }
  for (int64_t i = 0; i < a.numel(); ++i) {
    if (a.data()[i] != b.data()[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

LLM_TEST(Hf, RotaryWidthOfThePermutationIsThePartialOne) {
  // Круговая проверка этого НЕ видит, и это выяснилось порчей: число
  // поворачиваемых каналов берётся одним и тем же выражением при записи и при
  // чтении, поэтому подмена «поворачивается вся голова» сокращалась и
  // проходила все тесты до единого.
  //
  // Поэтому сверка идёт с ожидаемым, посчитанным здесь, и число 4 выписано в
  // тесте, а не взято из конфигурации. Ошибка в этом месте даёт работающую
  // модель с неправильными ответами: половина каналов повернулась бы, не
  // будучи повёрнутой у исходной модели.
  const llm::nn::ModelConfig config = small_qwen();
  LLM_CHECK_EQ(config.head_dim(), static_cast<int64_t>(6));
  LLM_CHECK_EQ(config.rope_rotary_dim, static_cast<int64_t>(4));
  // Вентиль на выходе внимания: на голову приходится запрос и её вентиль.
  const int64_t stride = 12;

  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 31337);

  // Слой 1 — полного внимания: период два, полным оказывается последний слой
  // группы.
  LLM_CHECK(config.layer_kind(1) == llm::nn::LayerKind::kAttention);
  const llm::Tensor ours =
      parameter_by_name(&source, "block.1.attention.query.weight");
  const llm::Tensor theirs =
      tensor_by_name(llm::serialize::export_hf_weights(&source),
                     "model.layers.1.self_attn.q_proj.weight");

  const llm::Tensor expected = llm::serialize::pairs_to_halves(
      transposed_here(ours), config.n_heads, stride, 4);
  LLM_CHECK_MSG(same_bits(theirs, expected),
                "записанная проекция запросов не совпала с перестановкой "
                "четырёх каналов на голову");

  // Сторож непустоты и смысла проверки сразу: перестановка на всю голову
  // обязана давать ДРУГУЮ матрицу. Совпади они — проверка не различала бы
  // ровно того, ради чего написана.
  const llm::Tensor whole = llm::serialize::pairs_to_halves(
      transposed_here(ours), config.n_heads, stride, 6);
  LLM_CHECK_MSG(!same_bits(expected, whole),
                "перестановка четырёх и шести каналов дала одно и то же — "
                "проверка ничего не различает");
}

LLM_TEST(Hf, ConvolutionWeightLosesOnlyTheUnitAxis) {
  // Свёртка — единственное место, где форма не просто транспонируется: у них
  // (каналы, 1, окно), у нас (каналы, окно). Порядок отводов при этом НЕ
  // переворачивается, и круговая проверка этого тоже не видит — переворот в
  // обе стороны сократился бы.
  //
  // Поэтому проверяется позиционно: элемент (канал, отвод) обязан остаться на
  // своём месте. Само утверждение «переворачивать не надо» проверено чтением
  // обеих сторон, и ссылки стоят в коде у conv_to_rows; тест закрепляет лишь
  // то, что наш перенос ему соответствует.
  const llm::nn::ModelConfig config = small_qwen();
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 5150);

  LLM_CHECK(config.layer_kind(0) == llm::nn::LayerKind::kLinearAttention);
  const llm::Tensor ours =
      parameter_by_name(&source, "block.0.linear_attention.conv");
  const llm::Tensor theirs =
      tensor_by_name(llm::serialize::export_hf_weights(&source),
                     "model.layers.0.linear_attn.conv1d.weight");

  LLM_CHECK_EQ(theirs.rank(), 3);
  LLM_CHECK_EQ(theirs.dim(0), config.linear_conv_dim());
  LLM_CHECK_EQ(theirs.dim(1), static_cast<int64_t>(1));
  LLM_CHECK_EQ(theirs.dim(2), config.linear_conv_kernel);

  float spread = 0.0f;
  for (int64_t channel = 0; channel < ours.dim(0); ++channel) {
    for (int64_t tap = 0; tap < ours.dim(1); ++tap) {
      LLM_CHECK_MSG(theirs(channel, 0, tap) == ours(channel, tap),
                    "канал " << channel << ", отвод " << tap
                             << " встал не на своё место");
      spread =
          std::max(spread, std::fabs(ours(channel, tap) - ours(channel, 0)));
    }
  }
  // Сторож непустоты: при одинаковых отводах переворот был бы незаметен.
  LLM_CHECK_MSG(spread > 1e-3f, "отводы почти одинаковы (" << spread
                                                           << "): переворот "
                                                              "был бы "
                                                              "незаметен");
}

LLM_TEST(Hf, ForeignNamesMapToOursExactlyAsRead) {
  // Таблица имён — запись того, что прочитано в их исходнике, и круговая
  // проверка её НЕ проверяет: имена берутся из одной таблицы и при записи, и
  // при чтении, поэтому подмена внутри таблицы сокращается. Порча это
  // подтвердила: обмен in_proj_b и in_proj_a местами проходил все тесты до
  // единого, а означает он, что beta станет распадом, а распад — beta.
  //
  // Поэтому соответствие выписано здесь буквально, вторым местом. Основания
  // прочитаны в modeling_qwen3_5.py: b = in_proj_b(x) и beta = b.sigmoid()
  // (622 и 650); a = in_proj_a(x) и g = -exp(A_log) * softplus(a + dt_bias)
  // (623 и 651); z = in_proj_z(x) идёт в вентильную нормировку (619 и 208).
  // То есть in_proj_b — это beta, in_proj_a — вход распада, in_proj_z —
  // вентиль.
  const llm::nn::ModelConfig config = small_qwen();
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 24601);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);

  // Слой 0 линейный, слой 1 полного внимания: период два.
  LLM_CHECK(config.layer_kind(0) == llm::nn::LayerKind::kLinearAttention);
  LLM_CHECK(config.layer_kind(1) == llm::nn::LayerKind::kAttention);

  const char* const transposed_pairs[][2] = {
      {"model.layers.0.linear_attn.in_proj_qkv.weight",
       "block.0.linear_attention.qkv.weight"},
      {"model.layers.0.linear_attn.in_proj_z.weight",
       "block.0.linear_attention.gate.weight"},
      {"model.layers.0.linear_attn.in_proj_b.weight",
       "block.0.linear_attention.beta.weight"},
      {"model.layers.0.linear_attn.in_proj_a.weight",
       "block.0.linear_attention.decay.weight"},
      {"model.layers.0.linear_attn.out_proj.weight",
       "block.0.linear_attention.output.weight"},
      {"model.layers.1.self_attn.v_proj.weight",
       "block.1.attention.value.weight"},
      {"model.layers.1.self_attn.o_proj.weight",
       "block.1.attention.output.weight"},
      {"model.layers.1.mlp.gate_proj.weight", "block.1.mlp.gate.weight"},
      {"model.layers.1.mlp.up_proj.weight", "block.1.mlp.up.weight"},
      {"model.layers.1.mlp.down_proj.weight", "block.1.mlp.down.weight"},
  };
  for (std::size_t i = 0;
       i < sizeof(transposed_pairs) / sizeof(transposed_pairs[0]); ++i) {
    const llm::Tensor theirs = tensor_by_name(exported, transposed_pairs[i][0]);
    const llm::Tensor ours = parameter_by_name(&source, transposed_pairs[i][1]);
    LLM_CHECK_MSG(same_bits(theirs, transposed_here(ours)),
                  std::string(transposed_pairs[i][0]) + " не равен "
                      << transposed_pairs[i][1] << " в транспонированном виде");
  }

  const char* const plain_pairs[][2] = {
      {"model.layers.0.linear_attn.dt_bias",
       "block.0.linear_attention.decay_bias"},
      {"model.layers.0.linear_attn.A_log",
       "block.0.linear_attention.decay_log"},
      {"model.layers.0.linear_attn.norm.weight",
       "block.0.linear_attention.norm"},
      {"model.layers.0.input_layernorm.weight",
       "block.0.attention_norm.weight"},
      {"model.layers.0.post_attention_layernorm.weight",
       "block.0.mlp_norm.weight"},
      {"model.embed_tokens.weight", "token_embedding"},
      {"model.norm.weight", "final_norm.weight"},
  };
  for (std::size_t i = 0; i < sizeof(plain_pairs) / sizeof(plain_pairs[0]);
       ++i) {
    const llm::Tensor theirs = tensor_by_name(exported, plain_pairs[i][0]);
    const llm::Tensor ours = parameter_by_name(&source, plain_pairs[i][1]);
    LLM_CHECK_MSG(same_bits(theirs, ours), std::string(plain_pairs[i][0])
                                               << " не равен "
                                               << plain_pairs[i][1]);
  }

  // Сторож смысла проверки: пары одинаковой формы обязаны быть РАЗНЫМИ,
  // иначе обмен их местами ничего не менял бы и сверка выше ничего не
  // различала бы. Таких пар здесь две: beta с распадом (обе d_model x головы
  // значений) и сдвиг под softplus с логарифмом распада (обе длины голов
  // значений).
  LLM_CHECK_MSG(
      !same_bits(
          parameter_by_name(&source, "block.0.linear_attention.beta.weight"),
          parameter_by_name(&source, "block.0.linear_attention.decay.weight")),
      "beta и распад совпали — обмен их местами был бы незаметен");
  LLM_CHECK_MSG(
      !same_bits(
          parameter_by_name(&source, "block.0.linear_attention.decay_bias"),
          parameter_by_name(&source, "block.0.linear_attention.decay_log")),
      "сдвиг и логарифм распада совпали — обмен был бы незаметен");
}

LLM_TEST(Hf, HybridModelWritesExactlyTheExpectedNames) {
  // Полный набор имён, выписанный здесь же. Ловит и переименование, и
  // пропущенный тензор, и лишний: у гибридной модели два набора имён, и
  // неполнота одного из них видна только сверкой набора целиком.
  const llm::nn::ModelConfig config = small_qwen();
  llm::nn::Model source(config, 4242);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);

  std::vector<std::string> expected;
  expected.push_back("model.embed_tokens.weight");
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    std::ostringstream prefix;
    prefix << "model.layers." << layer << ".";
    const std::string p = prefix.str();
    expected.push_back(p + "input_layernorm.weight");
    if (config.layer_kind(layer) == llm::nn::LayerKind::kLinearAttention) {
      expected.push_back(p + "linear_attn.in_proj_qkv.weight");
      expected.push_back(p + "linear_attn.in_proj_z.weight");
      expected.push_back(p + "linear_attn.in_proj_b.weight");
      expected.push_back(p + "linear_attn.in_proj_a.weight");
      expected.push_back(p + "linear_attn.out_proj.weight");
      expected.push_back(p + "linear_attn.dt_bias");
      expected.push_back(p + "linear_attn.A_log");
      expected.push_back(p + "linear_attn.norm.weight");
      expected.push_back(p + "linear_attn.conv1d.weight");
    } else {
      expected.push_back(p + "self_attn.q_proj.weight");
      expected.push_back(p + "self_attn.k_proj.weight");
      expected.push_back(p + "self_attn.v_proj.weight");
      expected.push_back(p + "self_attn.o_proj.weight");
      expected.push_back(p + "self_attn.q_norm.weight");
      expected.push_back(p + "self_attn.k_norm.weight");
    }
    expected.push_back(p + "post_attention_layernorm.weight");
    expected.push_back(p + "mlp.gate_proj.weight");
    expected.push_back(p + "mlp.up_proj.weight");
    expected.push_back(p + "mlp.down_proj.weight");
  }
  expected.push_back("model.norm.weight");
  expected.push_back("lm_head.weight");

  std::vector<std::string> written;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    written.push_back(exported[i].name);
  }
  std::sort(expected.begin(), expected.end());
  std::sort(written.begin(), written.end());
  LLM_CHECK_EQ(written.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    LLM_CHECK_MSG(
        written[i] == expected[i],
        "записано \"" << written[i] << "\", а ждали \"" << expected[i] << "\"");
  }
}

LLM_TEST(Hf, ImportReadsWeightsSplitAcrossFiles) {
  // Большие модели выкладывают несколькими файлами с индексом рядом. Проверка
  // сквозная: тот же набор тензоров разрезается на две части, и логиты обязаны
  // совпасть с исходными побитово.
  //
  // Граница проходит ПОСЕРЕДИНЕ набора, то есть внутри слоя. Так и бывает в
  // настоящих выпусках, и заодно это проверяет, что перенос не опирается на
  // предположение «слой целиком в одном файле».
  const llm::nn::ModelConfig config = small_qwen();
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 606);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  LLM_CHECK(exported.size() > 4);
  const std::size_t middle = exported.size() / 2;

  const std::string first_name = "llm_hf_split_a.safetensors";
  const std::string second_name = "llm_hf_split_b.safetensors";
  const std::string directory = "/tmp/";
  std::vector<NamedTensor> first(exported.begin(), exported.begin() + middle);
  std::vector<NamedTensor> second(exported.begin() + middle, exported.end());
  llm::serialize::write_safetensors(directory + first_name, first);
  llm::serialize::write_safetensors(directory + second_name, second);

  const std::string index_path = directory + "llm_hf_split.index.json";
  {
    std::ostringstream text;
    text << "{\"metadata\":{\"total_parameters\":" << source.parameter_count()
         << "},\"weight_map\":{";
    for (std::size_t i = 0; i < exported.size(); ++i) {
      text << (i == 0 ? "" : ",") << "\"" << exported[i].name << "\":\""
           << (i < middle ? first_name : second_name) << "\"";
    }
    text << "}}";
    std::ofstream file(index_path.c_str(), std::ios::binary);
    const std::string body = text.str();
    file.write(body.data(), static_cast<std::streamsize>(body.size()));
  }

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);

  const SafeTensors file = SafeTensors::load_sharded(index_path);
  LLM_CHECK_EQ(file.files().size(), static_cast<std::size_t>(2));
  // Сторож непустоты: обе части обязаны содержать тензоры, иначе проверка
  // свелась бы к обычному одиночному файлу.
  LLM_CHECK(!first.empty() && !second.empty());

  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  LLM_CHECK_EQ(before.numel(), after.numel());
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }

  std::remove((directory + first_name).c_str());
  std::remove((directory + second_name).c_str());
  std::remove(index_path.c_str());
}

namespace {

// Маленькая модель в раскладке Qwen3. От Llama её отличает ровно одно —
// нормировка запросов и ключей; нулевого центра веса и вентиля там нет.
llm::nn::ModelConfig small_qwen3() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 3;
  config.n_heads = 4;  // размерность головы 6
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = false;
  config.qk_norm = true;
  return config;
}

// Конфигурация Qwen3 по их же значениям по умолчанию
// (configuration_qwen3.py:41-64), но малого размера: настоящие числа здесь не
// нужны, а вот набор полей — нужен.
std::string qwen3_config(const std::string& extra) {
  return std::string("{") +
         "\"architectures\":[\"Qwen3ForCausalLM\"],"
         "\"model_type\":\"qwen3\","
         "\"vocab_size\":1024,"
         "\"hidden_size\":256,"
         "\"intermediate_size\":768,"
         "\"num_hidden_layers\":4,"
         "\"num_attention_heads\":8,"
         "\"num_key_value_heads\":2,"
         "\"head_dim\":32,"
         "\"hidden_act\":\"silu\","
         "\"rms_norm_eps\":1e-06,"
         "\"attention_bias\":false,"
         "\"tie_word_embeddings\":false,"
         "\"use_sliding_window\":false,"
         "\"max_window_layers\":28,"
         "\"rope_parameters\":{\"rope_type\":\"default\","
         "\"rope_theta\":1000000.0}" +
         extra + "}";
}

}  // namespace

LLM_TEST(Hf, ReadsQwen3Config) {
  const HfConfig config =
      llm::serialize::parse_hf_config(qwen3_config(""), "Qwen3", 1024);

  LLM_CHECK_EQ(config.model.d_model, static_cast<int64_t>(256));
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(32));
  LLM_CHECK(!config.tie_embeddings);
  LLM_EXPECT_NEAR(config.model.rope_theta, 1000000.0, 1.0);
  LLM_CHECK_EQ(config.architecture, std::string("Qwen3ForCausalLM"));

  // Главное отличие от Qwen3.5, и оно тонкое: нормировка запросов с ключами
  // есть, а нулевого центра веса и вентиля — нет. Перепутать это значит
  // получить модель, у которой все нормировки умножают примерно на единицу
  // вместо нужного.
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(!config.model.zero_centered_norm);
  LLM_CHECK(!config.model.attention_output_gate);

  // Линейных слоёв у Qwen3 не бывает, поворот полный.
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(0));

  config.model.validate();

  // Список слоёв целиком из полных читается и даёт тот же период ноль.
  const HfConfig with_list = llm::serialize::parse_hf_config(
      qwen3_config(",\"layer_types\":[\"full_attention\",\"full_attention\","
                   "\"full_attention\",\"full_attention\"]"),
      "Qwen3", 1024);
  LLM_CHECK_EQ(with_list.model.full_attention_period, static_cast<int64_t>(0));
  LLM_CHECK(with_list.model == config.model);
}

LLM_TEST(Hf, Qwen3RefusesSlidingWindowAndLinearLayers) {
  // Скользящее окно внимания теперь ЧИТАЕТСЯ. Флаг пишется отдельной строкой,
  // а не добавкой: в образце он уже есть со значением false, и добавка дала бы
  // ключ дважды — разбор взял бы первый, и проверка прошла бы молча. Ровно на
  // этом я уже попадался со списком слоёв.
  const std::string sliding_on =
      "{\"model_type\":\"qwen3\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":256,\"max_window_layers\":2}";
  const HfConfig windowed =
      llm::serialize::parse_hf_config(sliding_on, "п", 64);
  LLM_CHECK_EQ(windowed.model.sliding_window, static_cast<int64_t>(256));
  LLM_CHECK_EQ(windowed.model.full_attention_layers, static_cast<int64_t>(2));
  // Первые два слоя во всю историю, остальные в окно.
  LLM_CHECK_EQ(windowed.model.layer_window(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(windowed.model.layer_window(1), static_cast<int64_t>(0));
  LLM_CHECK_EQ(windowed.model.layer_window(2), static_cast<int64_t>(256));
  LLM_CHECK_EQ(windowed.model.layer_window(3), static_cast<int64_t>(256));
  windowed.model.validate();

  // А выключенное флагом окно безвредно: их разбор при выключенном флаге
  // обнуляет само число (configuration_qwen3.py:86), то есть окна там нет.
  const HfConfig plain =
      llm::serialize::parse_hf_config(qwen3_config(""), "п", 512);
  LLM_CHECK_EQ(plain.model.sliding_window, static_cast<int64_t>(0));

  // Список, объявляющий скользящие слои, при выключенном окне — расхождение,
  // и оно отвергается. Список и окно это два независимых утверждения об одном
  // и том же, и разойдись они, разница была бы видна только в ответах.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_config(",\"layer_types\":[\"full_attention\",\"full_attention\","
                   "\"sliding_attention\",\"sliding_attention\"]"),
      "п", 512));

  // А согласованный список читается, и это сторож непустоты для отказа выше.
  const std::string agreeing =
      "{\"model_type\":\"qwen3\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":256,\"max_window_layers\":2,"
      "\"layer_types\":[\"full_attention\",\"full_attention\","
      "\"sliding_attention\",\"sliding_attention\"]}";
  const HfConfig listed = llm::serialize::parse_hf_config(agreeing, "п", 64);
  LLM_CHECK_EQ(listed.model.full_attention_layers, static_cast<int64_t>(2));

  // А список, съехавший на один слой, — нет.
  const std::string shifted =
      "{\"model_type\":\"qwen3\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":256,\"max_window_layers\":2,"
      "\"layer_types\":[\"full_attention\",\"sliding_attention\","
      "\"sliding_attention\",\"sliding_attention\"]}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(shifted, "п", 64));

  // Линейные слои у Qwen3 невозможны, и список с ними означает, что модель не
  // Qwen3.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_config(",\"layer_types\":[\"linear_attention\","
                   "\"linear_attention\",\"linear_attention\","
                   "\"full_attention\"]"),
      "п", 512));

  // Поля линейного внимания — тоже: отметка «поле прочитано» зависит от
  // семейства, и у qwen3 этих полей нет.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_config(",\"linear_num_key_heads\":4"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_config(",\"full_attention_interval\":4"), "п", 512));
}

LLM_TEST(Hf, SlidingWindowWithoutItsFlagIsRefused) {
  // Если окно задано числом, а флага нет вовсе, непонятно, включено оно или
  // нет: их разбор обнуляет число при выключенном флаге
  // (configuration_qwen3.py:86), но в файле могло остаться и то и другое.
  // Решать за автора мы не станем.
  const std::string without_flag =
      "{\"model_type\":\"qwen3\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"sliding_window\":4096}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(without_flag, "п", 64));

  // Сторож непустоты: тот же файл без окна читается.
  const std::string clean =
      "{\"model_type\":\"qwen3\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5}";
  const HfConfig config = llm::serialize::parse_hf_config(clean, "п", 64);
  LLM_CHECK(config.model.qk_norm);
}

LLM_TEST(Hf, GeneratedQwen3ConfigIsReadBack) {
  const llm::nn::ModelConfig source = small_qwen3();
  const HfConfig parsed = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(source), "своё", source.max_seq_len);
  LLM_CHECK(parsed.model == source);
  LLM_CHECK_EQ(parsed.architecture, std::string("Qwen3ForCausalLM"));
}

LLM_TEST(Hf, Qwen3WeightsSurviveRoundTripThroughForeignLayout) {
  // Сквозная проверка для раскладки Qwen3. Веса там ллама-ские плюс две
  // нормировки на слой, и перестановка каналов у этих нормировок — то самое
  // место, где ошибка даёт работающую модель с неправильными ответами.
  const llm::nn::ModelConfig config = small_qwen3();
  llm::nn::Model source(config, 4242);
  // Заполнение разными числами обязательно: у свежей модели веса нормировок
  // постоянны, а перестановка постоянного вектора — он же сам.
  scatter_parameters(&source, 31415);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "/tmp/llm_hf_qwen3_roundtrip.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));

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
  float spread = 0.0f;
  for (int64_t i = 1; i < before.numel(); ++i) {
    spread = std::max(spread, std::fabs(before.data()[i] - before.data()[0]));
  }
  LLM_CHECK_MSG(spread > 1e-3f, "логиты почти одинаковы: сверять нечего");
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, OnlyThreeSetsOfBranchesAreExpressible) {
  // Развилки следуют из одного слова model_type, то есть наборами. Выразимых
  // наборов ровно три, и проверяется здесь именно это — и то, что проходит, и
  // то, что нет.
  //
  // Первая версия проверки раскладки требовала при любом из трёх признаков
  // все три сразу, и Qwen3 ей не проходил, хотя модель законна. Отсюда этот
  // тест: границу надо закрепить с обеих сторон.
  llm::serialize::hf_config_json(small_llama());  // пусто
  llm::serialize::hf_config_json(small_qwen3());  // одна нормировка q/k
  llm::serialize::hf_config_json(small_qwen());  // все три

  // Нулевой центр без нормировки запросов — такого семейства нет.
  llm::nn::ModelConfig zero_only = small_llama();
  zero_only.zero_centered_norm = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(zero_only));

  // Вентиль сам по себе — тоже нет.
  llm::nn::ModelConfig gate_only = small_llama();
  gate_only.attention_output_gate = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(gate_only));

  // Нормировка запросов плюс линейные слои, но без остальных двух — нет.
  llm::nn::ModelConfig qk_and_linear = small_qwen3();
  qk_and_linear.n_layers = 4;
  qk_and_linear.full_attention_period = 2;
  qk_and_linear.linear_key_heads = 2;
  qk_and_linear.linear_value_heads = 4;
  qk_and_linear.linear_key_head_dim = 4;
  qk_and_linear.linear_value_head_dim = 6;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(qk_and_linear));
}

LLM_TEST(Hf, ExplicitHeadDimSurvivesRoundTripThroughForeignLayout) {
  // Явная размерность головы обязана дойти до чужого файла и вернуться. Без
  // неё в файле чтение вывело бы её делением — другое число, — и формы весов
  // разошлись бы; а при совпадении числа с делением ошибка молчала бы.
  //
  // Поэтому проверка на модели, у которой n_heads * head_dim НЕ равно
  // d_model: 4 головы по 8 каналов при d_model 24.
  llm::nn::ModelConfig config = small_llama();
  config.attention_head_dim = 8;
  config.validate();
  LLM_CHECK(config.attention_dim() != config.d_model);

  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 2718);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string text = llm::serialize::hf_config_json(config);
  // Поле обязано появиться в файле: без него чтение не узнает размерность.
  LLM_CHECK_MSG(text.find("\"head_dim\": 8") != std::string::npos,
                "в описании нет head_dim:\n" + text);

  const HfConfig read =
      llm::serialize::parse_hf_config(text, "своё", config.max_seq_len);
  LLM_CHECK(read.model == config);

  const std::string path = "/tmp/llm_hf_head_dim.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  LLM_CHECK_EQ(before.numel(), after.numel());
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, QwenWithIndependentHeadDimRoundTrips) {
  // То же для Qwen3.5, где к этому добавляются вентиль (двойная ширина
  // проекции запросов) и частичный поворот. Перестановка каналов считает от
  // размерности головы, и если бы она бралась делением, переставились бы не те
  // строки — при этом формы совпали бы, а числа нет.
  llm::nn::ModelConfig config = small_qwen();
  config.attention_head_dim = 8;  // делением вышло бы 6
  config.rope_rotary_dim = 4;
  config.validate();
  LLM_CHECK_EQ(config.head_dim(), static_cast<int64_t>(8));

  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 1618);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  LLM_CHECK(read.model == config);

  const std::string path = "/tmp/llm_hf_qwen_head_dim.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  llm::serialize::import_hf_weights(file, read, &restored);
  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся");
  }
  std::remove(path.c_str());
}

namespace {

// Маленькая модель в раскладке Qwen2 (она же Qwen2.5). От Llama её отличает
// ровно одно: свободные члены у проекций запроса, ключа и значения.
llm::nn::ModelConfig small_qwen2() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;  // размерность головы 6
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = false;
  config.attention_qkv_bias = true;
  return config;
}

std::string qwen2_config(const std::string& extra) {
  return std::string("{") +
         "\"architectures\":[\"Qwen2ForCausalLM\"],"
         "\"model_type\":\"qwen2\","
         "\"vocab_size\":1024,"
         "\"hidden_size\":256,"
         "\"intermediate_size\":768,"
         "\"num_hidden_layers\":4,"
         "\"num_attention_heads\":8,"
         "\"num_key_value_heads\":2,"
         "\"hidden_act\":\"silu\","
         "\"rms_norm_eps\":1e-06,"
         "\"tie_word_embeddings\":false,"
         "\"use_sliding_window\":false,"
         "\"max_window_layers\":28,"
         "\"rope_parameters\":{\"rope_type\":\"default\","
         "\"rope_theta\":1000000.0}" +
         extra + "}";
}

// Перестановка вектора, индексированного выходным каналом, посчитанная ЗДЕСЬ
// через открытую примитивную функцию. Нужна затем, чтобы ожидаемое в тесте не
// зависело от того, какие числа выбрал импорт.
llm::Tensor permuted_vector_here(const llm::Tensor& input, int64_t heads,
                                 int64_t head_stride, int64_t rotary) {
  const int64_t width = input.dim(0);
  llm::Tensor column = llm::Tensor::uninitialized(llm::Shape({width, 1}));
  for (int64_t i = 0; i < width; ++i) {
    column(i, 0) = input.data()[i];
  }
  const llm::Tensor moved =
      llm::serialize::pairs_to_halves(column, heads, head_stride, rotary);
  llm::Tensor out = llm::Tensor::uninitialized(llm::Shape({width}));
  for (int64_t i = 0; i < width; ++i) {
    out.data()[i] = moved(i, 0);
  }
  return out;
}

}  // namespace

LLM_TEST(Hf, ReadsQwen2Config) {
  const HfConfig config =
      llm::serialize::parse_hf_config(qwen2_config(""), "Qwen2", 1024);

  LLM_CHECK_EQ(config.model.d_model, static_cast<int64_t>(256));
  LLM_CHECK_EQ(config.architecture, std::string("Qwen2ForCausalLM"));
  LLM_EXPECT_NEAR(config.model.rope_theta, 1000000.0, 1.0);

  // Единственная развилка семейства — и её в файле нет: у Qwen2 свободные
  // члены зашиты в код (modeling_qwen2.py:181-183), поля для них не
  // существует.
  LLM_CHECK(config.model.attention_qkv_bias);
  // И ничего из того, что есть у Qwen3 и Qwen3.5.
  LLM_CHECK(!config.model.qk_norm);
  LLM_CHECK(!config.model.zero_centered_norm);
  LLM_CHECK(!config.model.attention_output_gate);
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(0));
  config.model.validate();

  // Скользящее окно читается так же, как у Qwen3: поля те же
  // (configuration_qwen2.py:73-76).
  const std::string sliding_on =
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":128,\"max_window_layers\":1}";
  const HfConfig windowed =
      llm::serialize::parse_hf_config(sliding_on, "п", 64);
  LLM_CHECK_EQ(windowed.model.sliding_window, static_cast<int64_t>(128));
  LLM_CHECK_EQ(windowed.model.full_attention_layers, static_cast<int64_t>(1));
  // Свободные члены при этом на месте: признаки независимы.
  LLM_CHECK(windowed.model.attention_qkv_bias);

  // Поля линейного внимания и список со скользящими слоями — тоже.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen2_config(",\"linear_num_key_heads\":4"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen2_config(",\"layer_types\":[\"full_attention\",\"full_attention\","
                   "\"sliding_attention\",\"sliding_attention\"]"),
      "п", 512));
}

LLM_TEST(Hf, LlamaAttentionBiasIsStillRefused) {
  // У Llama и Qwen3 поле attention_bias включает свободные члены у ВСЕХ
  // четырёх проекций, выходную включительно (modeling_llama.py:219-228). У нас
  // есть только набор Qwen2 — у трёх. Это другое устройство, и принять его за
  // своё значило бы считать выходную проекцию со сдвигом, которого у неё быть
  // не должно.
  const std::string with_bias =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"attention_bias\":true}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(with_bias, "п", 64));

  // Сторож непустоты: то же без флага читается, и свободных членов там нет.
  const std::string without =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"attention_bias\":false}";
  const HfConfig plain = llm::serialize::parse_hf_config(without, "п", 64);
  LLM_CHECK(!plain.model.attention_qkv_bias);
}

LLM_TEST(Hf, GeneratedQwen2ConfigIsReadBack) {
  const llm::nn::ModelConfig source = small_qwen2();
  const std::string text = llm::serialize::hf_config_json(source);
  // Поля attention_bias в описании Qwen2 быть не должно: их класс его не
  // объявляет, а свободные члены следуют из семейства.
  LLM_CHECK_MSG(text.find("attention_bias") == std::string::npos,
                "в описании Qwen2 оказалось поле attention_bias:\n" + text);
  LLM_CHECK_MSG(text.find("\"model_type\": \"qwen2\"") != std::string::npos,
                text);

  const HfConfig parsed =
      llm::serialize::parse_hf_config(text, "своё", source.max_seq_len);
  LLM_CHECK(parsed.model == source);
  LLM_CHECK_EQ(parsed.architecture, std::string("Qwen2ForCausalLM"));
}

LLM_TEST(Hf, Qwen2WeightsSurviveRoundTripThroughForeignLayout) {
  const llm::nn::ModelConfig config = small_qwen2();
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 1234567);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "/tmp/llm_hf_qwen2_roundtrip.safetensors";
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  llm::serialize::write_safetensors(path, exported);

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  // Ни одного тензора мимо: свободных членов три на слой, и пропущенный
  // остался бы в неиспользованных.
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }

  // И выходной проекции свободного члена быть не должно — ни у нас, ни в файле.
  for (std::size_t i = 0; i < exported.size(); ++i) {
    LLM_CHECK_MSG(
        exported[i].name.find("o_proj.bias") == std::string::npos,
        "записан свободный член выходной проекции: " << exported[i].name);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, QkvBiasIsPermutedLikeItsRows) {
  // Свободный член прибавляется к выходному каналу с тем же номером, а каналы
  // мы переставляем — значит и его надо переставлять. Круговая проверка этого
  // НЕ видит: перестановка идёт одной функцией при записи и при чтении, и её
  // пропуск сокращается. Та же слепота, что у числа поворачиваемых каналов и у
  // таблицы имён.
  //
  // Поэтому сверка с ожидаемым, посчитанным здесь, и числа выписаны в тесте.
  llm::nn::ModelConfig config = small_qwen2();
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.validate();
  const int64_t head_dim = config.head_dim();  // 24 / 4 = 6
  LLM_CHECK_EQ(head_dim, static_cast<int64_t>(6));

  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 987654);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);

  // Запрос: четыре головы по шесть каналов, поворот полный.
  const llm::Tensor ours_q =
      parameter_by_name(&source, "block.0.attention.query.bias");
  const llm::Tensor theirs_q =
      tensor_by_name(exported, "model.layers.0.self_attn.q_proj.bias");
  LLM_CHECK(same_bits(theirs_q, permuted_vector_here(ours_q, 4, 6, 6)));

  // Ключ: голов ключей две.
  const llm::Tensor ours_k =
      parameter_by_name(&source, "block.0.attention.key.bias");
  const llm::Tensor theirs_k =
      tensor_by_name(exported, "model.layers.0.self_attn.k_proj.bias");
  LLM_CHECK(same_bits(theirs_k, permuted_vector_here(ours_k, 2, 6, 6)));

  // А значение НЕ переставляется: значения не вращаются вовсе, и
  // перестановка там испортила бы веса.
  const llm::Tensor ours_v =
      parameter_by_name(&source, "block.0.attention.value.bias");
  const llm::Tensor theirs_v =
      tensor_by_name(exported, "model.layers.0.self_attn.v_proj.bias");
  LLM_CHECK_MSG(same_bits(theirs_v, ours_v),
                "свободный член значений переставлен, а не должен");

  // Сторож смысла проверки: перестановка обязана что-то МЕНЯТЬ. Совпади она с
  // тождественной — проверки выше не различали бы ровно того, ради чего
  // написаны.
  LLM_CHECK_MSG(!same_bits(theirs_q, ours_q),
                "перестановка свободного члена запроса ничего не изменила — "
                "проверка ничего не различает");
  LLM_CHECK_MSG(!same_bits(theirs_k, ours_k),
                "перестановка свободного члена ключа ничего не изменила");
}

LLM_TEST(Hf, QkvBiasDoesNotMixWithOtherFamilies) {
  // Свободные члены — признак только Qwen2: у Qwen3 и Qwen3.5 их нет вовсе
  // (configuration_qwen3.py:75). Сочетания невыразимы.
  llm::serialize::hf_config_json(small_qwen2());  // сторож непустоты

  llm::nn::ModelConfig with_qk = small_qwen2();
  with_qk.qk_norm = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(with_qk));

  llm::nn::ModelConfig with_gate = small_qwen2();
  with_gate.zero_centered_norm = true;
  with_gate.attention_output_gate = true;
  with_gate.qk_norm = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(with_gate));

  llm::nn::ModelConfig with_linear = small_qwen2();
  with_linear.n_layers = 4;
  with_linear.full_attention_period = 2;
  with_linear.linear_key_heads = 2;
  with_linear.linear_value_heads = 4;
  with_linear.linear_key_head_dim = 4;
  with_linear.linear_value_head_dim = 6;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(with_linear));
}

LLM_TEST(Hf, SlidingWindowSurvivesRoundTripThroughForeignLayout) {
  // Окно не меняет ни одного веса — и именно поэтому его легко потерять: все
  // формы сойдутся, перенос пройдёт, а модель будет смотреть во всю историю
  // вместо окна. Проверяется поэтому не веса, а то, что описание доносит окно
  // и что чтение сверяет его с моделью.
  llm::nn::ModelConfig config = small_qwen2();
  config.n_layers = 4;
  config.sliding_window = 8;
  config.full_attention_layers = 1;
  config.validate();

  const std::string text = llm::serialize::hf_config_json(config);
  // Все три поля обязаны быть в файле: по их разбору число без флага ничего не
  // значит, а без max_window_layers схема слоёв была бы другой.
  LLM_CHECK_MSG(text.find("\"sliding_window\": 8") != std::string::npos, text);
  LLM_CHECK_MSG(text.find("\"use_sliding_window\": true") != std::string::npos,
                text);
  LLM_CHECK_MSG(text.find("\"max_window_layers\": 1") != std::string::npos,
                text);
  // И список слоёв обязан помечать скользящие — так выглядит их настоящий файл.
  LLM_CHECK_MSG(text.find("\"full_attention\", \"sliding_attention\"") !=
                    std::string::npos,
                text);

  const HfConfig read =
      llm::serialize::parse_hf_config(text, "своё", config.max_seq_len);
  LLM_CHECK(read.model == config);

  // Сквозной прогон весов: модель с окном и описание с окном должны сойтись.
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 8080);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "/tmp/llm_hf_window.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  llm::serialize::import_hf_weights(file, read, &restored);
  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся");
  }

  // А модель без окна с этим описанием читаться не должна: развилки сверяются.
  llm::nn::ModelConfig plain = config;
  plain.sliding_window = 0;
  plain.full_attention_layers = 0;
  llm::nn::Model wrong(plain, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &wrong));
  std::remove(path.c_str());
}

LLM_TEST(Hf, SlidingWindowIsNotExpressibleForLlamaOrQwen35) {
  // Полей use_sliding_window и max_window_layers нет ни в LlamaConfig, ни в
  // Qwen3_5TextConfig. Записать окно в такой файл нечем, а потерять его молча
  // нельзя: модель смотрела бы во всю историю вместо окна.
  llm::nn::ModelConfig llama = small_llama();
  llama.n_layers = 4;
  llama.sliding_window = 8;
  llama.full_attention_layers = 1;
  llama.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(llama));

  llm::nn::ModelConfig hybrid = small_qwen();
  hybrid.sliding_window = 8;
  hybrid.full_attention_layers = 1;
  hybrid.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(hybrid));

  // Сторожи непустоты: у qwen2 и qwen3 окно выразимо.
  llm::nn::ModelConfig qwen2 = small_qwen2();
  qwen2.n_layers = 4;
  qwen2.sliding_window = 8;
  qwen2.full_attention_layers = 1;
  qwen2.validate();
  llm::serialize::hf_config_json(qwen2);

  llm::nn::ModelConfig qwen3 = small_qwen3();
  qwen3.n_layers = 4;
  qwen3.sliding_window = 8;
  qwen3.full_attention_layers = 1;
  qwen3.validate();
  llm::serialize::hf_config_json(qwen3);
}

LLM_TEST(Hf, WindowBeyondAllLayersReadsAsNoWindow) {
  // Самый жизненный случай, и я его сперва не покрыл: у Qwen2 и Qwen3
  // max_window_layers по умолчанию равен 28 (configuration_qwen2.py:75), так
  // что у любой модели с меньшим числом слоёв скользящих слоёв не остаётся ни
  // одного — даже при включённом флаге.
  //
  // Их разбор в этом случае выдаёт список целиком из full_attention
  // (configuration_qwen2.py:87-93), то есть окна там нет. Мы записываем то же
  // одним способом — нулём; иначе у «окна нет» вышло бы два написания, а
  // конфигурация с числом слоёв больше их количества ещё и не прошла бы
  // проверку.
  const std::string text =
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":4096,\"max_window_layers\":28}";
  const HfConfig config = llm::serialize::parse_hf_config(text, "п", 64);
  LLM_CHECK_EQ(config.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.full_attention_layers, static_cast<int64_t>(0));
  config.model.validate();
  LLM_CHECK_EQ(config.model.layer_window(3), static_cast<int64_t>(0));

  // И то же без явного max_window_layers: значение по умолчанию их, 28.
  const std::string implied =
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":4096}";
  const HfConfig by_default = llm::serialize::parse_hf_config(implied, "п", 64);
  LLM_CHECK_EQ(by_default.model.sliding_window, static_cast<int64_t>(0));

  // Сторож непустоты: при max_window_layers МЕНЬШЕ числа слоёв окно остаётся.
  const std::string inside =
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":64,\"max_window_layers\":3}";
  const HfConfig kept = llm::serialize::parse_hf_config(inside, "п", 64);
  LLM_CHECK_EQ(kept.model.sliding_window, static_cast<int64_t>(64));
  LLM_CHECK_EQ(kept.model.full_attention_layers, static_cast<int64_t>(3));
}

// --- Разреженный FFN в чужих описаниях ---
//
// Три семейства, и различаются они не только именем. У Qwen3-MoE общего
// эксперта нет вовсе, у двух других он есть всегда; у Qwen3.5-MoE нет полей
// decoder_sparse_step и norm_topk_prob, потому что разреженный слой там
// каждый и нормировка весов безусловна. Ошибка в любом из этих мест даёт
// работающую модель с неправильными ответами.

namespace {

// Добавляет поля к готовому описанию, со сторожем от ловушки, на которую этот
// файл уже попадался дважды: если поле есть и в основе, и в добавке, то в
// JSON оно встречается ДВА раза, разбор берёт первое, добавка молча не
// действует — и тест проходит, ничего не проверив.
std::string json_with(const std::string& base, const std::string& extra) {
  LLM_CHECK(!base.empty() && base[base.size() - 1] == '}');
  LLM_CHECK(extra.empty() || extra[0] == ',');
  // Имена полей добавки: всё между кавычками перед двоеточием.
  for (std::size_t i = 0; i + 1 < extra.size(); ++i) {
    if (extra[i] != '"') {
      continue;
    }
    const std::size_t close = extra.find('"', i + 1);
    if (close == std::string::npos || close + 1 >= extra.size() ||
        extra[close + 1] != ':') {
      continue;
    }
    const std::string key = extra.substr(i, close + 2 - i);
    LLM_CHECK_MSG(base.find(key) == std::string::npos,
                  "поле " << key
                          << " уже есть в основе описания: в JSON оно "
                             "встретится дважды, и добавка молча не "
                             "подействует");
    i = close + 1;
  }
  return base.substr(0, base.size() - 1) + extra + "}";
}

// Основа описания Qwen3-MoE. Полей разреженного FFN здесь ровно столько,
// сколько нужно, чтобы описание было осмысленным: остальные добавляются
// через json_with, и из-за сторожа выше их нельзя добавить дважды.
std::string qwen3_moe_base() {
  return std::string("{") +
         "\"architectures\":[\"Qwen3MoeForCausalLM\"],"
         "\"model_type\":\"qwen3_moe\","
         "\"vocab_size\":1024,"
         "\"hidden_size\":256,"
         "\"intermediate_size\":768,"
         "\"num_hidden_layers\":4,"
         "\"num_attention_heads\":8,"
         "\"num_key_value_heads\":2,"
         "\"hidden_act\":\"silu\","
         "\"rms_norm_eps\":1e-06,"
         "\"tie_word_embeddings\":false,"
         "\"moe_intermediate_size\":96,"
         "\"num_experts\":8,"
         "\"num_experts_per_tok\":2,"
         "\"rope_parameters\":{\"rope_type\":\"default\","
         "\"rope_theta\":1000000.0}}";
}

std::string qwen3_moe_config(const std::string& extra) {
  return json_with(qwen3_moe_base(), extra);
}

}  // namespace

LLM_TEST(Hf, ReadsQwen3MoeConfig) {
  const HfConfig config =
      llm::serialize::parse_hf_config(qwen3_moe_config(""), "Qwen3-MoE", 1024);

  LLM_CHECK_EQ(config.model.moe_experts, static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.model.moe_experts_per_token, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.model.moe_hidden, static_cast<int64_t>(96));
  // Шага и нормировки весов в основе описания нет — проверяются их значения
  // по умолчанию (configuration_qwen3_moe.py:70, 74), а чтение самих полей —
  // ниже.
  LLM_CHECK_EQ(config.model.moe_period, static_cast<int64_t>(1));
  LLM_CHECK(!config.model.moe_normalize_weights);
  // Общего эксперта у Qwen3-MoE нет вовсе: в их блоке только роутер и
  // эксперты (modeling_qwen3_moe.py:271-275).
  LLM_CHECK_EQ(config.model.moe_shared_hidden, static_cast<int64_t>(0));
  // Ширина плотного FFN прочитана и осталась своей: при шаге 1 плотных слоёв
  // нет, но поле у них объявлено, и терять его незачем.
  LLM_CHECK_EQ(config.model.ffn_hidden, static_cast<int64_t>(768));

  // Развилки — те же, что у плотного Qwen3: нормировка запросов с ключами
  // есть, нулевого центра и вентиля нет.
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(!config.model.zero_centered_norm);
  LLM_CHECK(!config.model.attention_output_gate);
  LLM_CHECK(!config.model.attention_qkv_bias);
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(0));
  config.model.validate();

  // Второе имя того же числа: у Qwen3-MoE стоит attribute_map, и
  // num_local_experts означает то же, что num_experts
  // (configuration_qwen3_moe.py:26-28).
  const std::string aliased =
      "{\"model_type\":\"qwen3_moe\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"num_local_experts\":5,"
      "\"num_experts_per_tok\":2,\"moe_intermediate_size\":8}";
  const HfConfig alias = llm::serialize::parse_hf_config(aliased, "п", 64);
  LLM_CHECK_EQ(alias.model.moe_experts, static_cast<int64_t>(5));

  // А два имени с разными числами — отказ: гадать, которое верно, нельзя.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"num_local_experts\":7"), "п", 512));
  // Совпадающие — можно.
  const HfConfig agreed = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"num_local_experts\":8"), "п", 512);
  LLM_CHECK_EQ(agreed.model.moe_experts, static_cast<int64_t>(8));

  // Шаг больше единицы — разреженным становится каждый второй слой.
  const HfConfig stepped = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"decoder_sparse_step\":2"), "п", 512);
  LLM_CHECK_EQ(stepped.model.moe_period, static_cast<int64_t>(2));
  LLM_CHECK(!stepped.model.layer_is_sparse(0));
  LLM_CHECK(stepped.model.layer_is_sparse(1));

  // Нормировка весов роутера — поле, и оно читается.
  const HfConfig renormed = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"norm_topk_prob\":true"), "п", 512);
  LLM_CHECK(renormed.model.moe_normalize_weights);

  // Общего эксперта у этого семейства нет, и поле для него — признак того,
  // что модель не Qwen3-MoE.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"shared_expert_intermediate_size\":64"), "п", 512));
}

LLM_TEST(Hf, Qwen3MoeBalanceCoefficientNeedsTheFlag) {
  // Коэффициент вспомогательных потерь у них действует только при включённом
  // output_router_logits: без флага слагаемое к потерям не добавляется вовсе.
  // Значит коэффициент без флага — это ноль, а не число из файла.
  const HfConfig quiet = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"router_aux_loss_coef\":0.01"), "п", 512);
  LLM_EXPECT_NEAR(quiet.model.moe_balance_coef, 0.0, 1e-9);

  const HfConfig loud = llm::serialize::parse_hf_config(
      qwen3_moe_config(
          ",\"router_aux_loss_coef\":0.01,\"output_router_logits\":true"),
      "п", 512);
  LLM_EXPECT_NEAR(loud.model.moe_balance_coef, 0.01, 1e-9);

  // Флаг без числа берёт их значение по умолчанию
  // (configuration_qwen3_moe.py:111).
  const HfConfig defaulted = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"output_router_logits\":true"), "п", 512);
  LLM_EXPECT_NEAR(defaulted.model.moe_balance_coef, 0.001, 1e-9);
}

LLM_TEST(Hf, Qwen3MoeWindowCoversEveryLayer) {
  // У Qwen3-MoE окно включается на ВСЕ слои сразу: маска выбирается одним
  // условием на модель (modeling_qwen3_moe.py:473), а поля max_window_layers
  // их класс не объявляет. Схема «первые слои полные» здесь не при чём, и
  // число первых полных слоёв обязано выйти нулевым.
  const HfConfig windowed = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"use_sliding_window\":true,\"sliding_window\":64"),
      "п", 512);
  LLM_CHECK_EQ(windowed.model.sliding_window, static_cast<int64_t>(64));
  LLM_CHECK_EQ(windowed.model.full_attention_layers, static_cast<int64_t>(0));
  LLM_CHECK_EQ(windowed.model.layer_window(0), static_cast<int64_t>(64));
  windowed.model.validate();

  // А max_window_layers при включённом окне — отказ: их код это поле не
  // читает, и принять файл значило бы собрать модель не с той схемой слоёв,
  // чем задумал автор файла.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"use_sliding_window\":true,\"sliding_window\":64,"
                       "\"max_window_layers\":2"),
      "п", 512));
  // Ноль допустим: он означает то же, что и отсутствие поля.
  const HfConfig zero = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"use_sliding_window\":true,\"sliding_window\":64,"
                       "\"max_window_layers\":0"),
      "п", 512);
  LLM_CHECK_EQ(zero.model.full_attention_layers, static_cast<int64_t>(0));
}

LLM_TEST(Hf, ReadsQwen2MoeConfig) {
  const std::string text =
      "{\"architectures\":[\"Qwen2MoeForCausalLM\"],"
      "\"model_type\":\"qwen2_moe\",\"vocab_size\":1024,\"hidden_size\":256,"
      "\"intermediate_size\":768,\"num_hidden_layers\":4,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":2,"
      "\"rms_norm_eps\":1e-06,\"decoder_sparse_step\":1,"
      "\"moe_intermediate_size\":96,"
      "\"shared_expert_intermediate_size\":192,\"num_experts\":8,"
      "\"num_experts_per_tok\":4,\"norm_topk_prob\":true}";
  const HfConfig config =
      llm::serialize::parse_hf_config(text, "Qwen2-MoE", 1024);

  LLM_CHECK_EQ(config.model.moe_experts, static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.model.moe_shared_hidden, static_cast<int64_t>(192));
  LLM_CHECK(config.model.moe_normalize_weights);
  // Свободные члены у проекций: у Qwen2-MoE это ПОЛЕ со значением по
  // умолчанию «истина» (configuration_qwen2_moe.py:101), а не зашитая в код
  // истина, как у Qwen2.
  LLM_CHECK(config.model.attention_qkv_bias);
  // И никакой нормировки запросов с ключами — это семейство Qwen2.
  LLM_CHECK(!config.model.qk_norm);
  config.model.validate();

  // Поле выключает их так же, как включает.
  const std::string without = json_with(text, ",\"qkv_bias\":false");
  const HfConfig plain = llm::serialize::parse_hf_config(without, "п", 1024);
  LLM_CHECK(!plain.model.attention_qkv_bias);

  // Скользящее окно у Qwen2-MoE устроено иначе: скользящими объявляются слои
  // с чётным номером и только до max_window_layers
  // (configuration_qwen2_moe.py:86-93). Через слой наша схема не выражается,
  // и файл обязан быть отвергнут.
  const std::string windowed =
      json_with(text,
                ",\"use_sliding_window\":true,\"sliding_window\":64,"
                "\"max_window_layers\":2");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(windowed, "п", 1024));
}

LLM_TEST(Hf, ReadsQwen35MoeConfig) {
  // У Qwen3.5-MoE нет полей intermediate_size, decoder_sparse_step и
  // norm_topk_prob вовсе: плотных слоёв не бывает, разреженный каждый, а
  // деление весов роутера на их сумму стоит в коде безусловно.
  const std::string text =
      "{\"architectures\":[\"Qwen3_5MoeForCausalLM\"],"
      "\"model_type\":\"qwen3_5_moe_text\",\"vocab_size\":1024,"
      "\"hidden_size\":256,\"num_hidden_layers\":4,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":2,"
      "\"head_dim\":32,\"rms_norm_eps\":1e-06,"
      "\"moe_intermediate_size\":96,"
      "\"shared_expert_intermediate_size\":96,\"num_experts\":8,"
      "\"num_experts_per_tok\":2,\"linear_num_key_heads\":8,"
      "\"linear_num_value_heads\":16,\"linear_key_head_dim\":16,"
      "\"linear_value_head_dim\":16,\"linear_conv_kernel_dim\":4}";
  const HfConfig config =
      llm::serialize::parse_hf_config(text, "Qwen3.5-MoE", 1024);

  LLM_CHECK_EQ(config.model.moe_experts, static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.model.moe_period, static_cast<int64_t>(1));
  LLM_CHECK(config.model.moe_normalize_weights);
  LLM_CHECK_EQ(config.model.moe_shared_hidden, static_cast<int64_t>(96));
  // Ширина плотного FFN взята равной ширине эксперта: плотных слоёв нет, и у
  // числа должно быть одно написание, а не произвольное.
  LLM_CHECK_EQ(config.model.ffn_hidden, config.model.moe_hidden);

  // Все развилки Qwen3.5 на месте: это то же семейство плюс разреженный FFN.
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(config.model.zero_centered_norm);
  LLM_CHECK(config.model.attention_output_gate);
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(8));
  config.model.validate();

  // Поля, которых у этого семейства нет, означают, что модель не та.
  const std::string with_step = json_with(text, ",\"decoder_sparse_step\":2");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(with_step, "п", 1024));
  const std::string with_norm = json_with(text, ",\"norm_topk_prob\":true");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(with_norm, "п", 1024));
  const std::string with_dense = json_with(text, ",\"intermediate_size\":512");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(with_dense, "п", 1024));

  // И многомодальный выпуск отвергается с указанием текстового.
  const std::string multimodal =
      "{\"model_type\":\"qwen3_5_moe\",\"vocab_size\":32}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(multimodal, "п", 64));
}

LLM_TEST(Hf, SparseFfnFieldsRefusedInDenseFamilies) {
  // Поля разреженного FFN у плотной модели означают, что модель не плотная.
  // Молча пропустить их нельзя: модель собралась бы с одним FFN на слой
  // вместо восьми экспертов, веса не нашлись бы — но это в лучшем случае, а в
  // худшем файл содержал бы и те и другие.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen2_config(",\"num_experts\":8"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen2_config(",\"moe_intermediate_size\":96"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen2_config(",\"decoder_sparse_step\":1"), "п", 512));
  // И у Llama тоже.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"num_experts\":4}",
      "п", 64));
}

LLM_TEST(Hf, SparseFfnRefusesSchemesWeCannotRepresent) {
  // Список исключений из шага не выражается, если это не плотные ПЕРВЫЕ слои:
  // исключение из середины одной границей не записать.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[1]"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[0,2]"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[0,0]"), "п", 512));
  // А список 0..k-1 — это наши плотные первые слои, в любом порядке.
  const HfConfig first_one = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[0]"), "п", 512);
  LLM_CHECK_EQ(first_one.model.moe_first_dense, static_cast<int64_t>(1));
  LLM_CHECK(!first_one.model.layer_is_sparse(0) &&
            first_one.model.layer_is_sparse(1));
  const HfConfig first_two = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[1,0]"), "п", 512);
  LLM_CHECK_EQ(first_two.model.moe_first_dense, static_cast<int64_t>(2));
  // Пустой список — их значение по умолчанию, и он ничего не меняет.
  const HfConfig empty = llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"mlp_only_layers\":[]"), "п", 512);
  LLM_CHECK_EQ(empty.model.moe_period, static_cast<int64_t>(1));

  // Шаг, при котором не осталось ни одного разреженного слоя. У них модель
  // выходит плотной, а у нас «эксперты есть, но ни в одном слое» не
  // выражается.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"decoder_sparse_step\":5"), "п", 512));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"decoder_sparse_step\":0"), "п", 512));
  // Нулевое число экспертов.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      qwen3_moe_config(",\"num_experts\":0"), "п", 512));
}

// --- Разреженный FFN: перенос весов ---

namespace {

// Модель в раскладке Qwen3-MoE: развилки Qwen3 плюс разреженный FFN без
// общего эксперта.
llm::nn::ModelConfig small_qwen3_moe() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = false;
  config.qk_norm = true;
  config.moe_experts = 3;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 16;
  config.moe_period = 1;
  config.moe_normalize_weights = true;
  config.validate();
  return config;
}

// Модель в раскладке Qwen2-MoE: свободные члены у проекций, общий эксперт,
// шаг два — то есть в стеке оба вида FFN.
llm::nn::ModelConfig small_qwen2_moe() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.tie_embeddings = false;
  config.attention_qkv_bias = true;
  config.moe_experts = 3;
  config.moe_experts_per_token = 1;
  config.moe_hidden = 16;
  config.moe_shared_hidden = 20;
  config.moe_period = 2;
  config.validate();
  return config;
}

// Модель в раскладке Qwen3.5-MoE: гибридный стек плюс разреженный FFN с общим
// экспертом на каждом слое.
llm::nn::ModelConfig small_qwen35_moe() {
  llm::nn::ModelConfig config = small_qwen();
  config.moe_experts = 3;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 40;  // у этого семейства обязано совпадать с ffn_hidden
  config.moe_shared_hidden = 20;
  config.moe_period = 1;
  config.moe_normalize_weights = true;
  config.validate();
  return config;
}

// Сквозная проверка: запись в чужой раскладке, чтение обратно, те же логиты
// побитово. Вынесена в функцию — три семейства проверяются одним и тем же
// способом, и расхождение между проверками скрыло бы разницу между
// семействами.
void expect_round_trip(const llm::nn::ModelConfig& config, const char* path,
                       int64_t batch, int64_t seq) {
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 90210);

  std::vector<int32_t> ids;
  for (int64_t i = 0; i < batch * seq; ++i) {
    ids.push_back(static_cast<int32_t>((i * 7 + 1) % config.vocab_size));
  }
  const llm::Tensor before =
      source.forward(ids, batch, seq).value().contiguous();

  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  llm::serialize::write_safetensors(path, exported);

  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  // Описание обязано вернуть ту же конфигурацию целиком, а не только размеры:
  // нормировка весов роутера и коэффициент балансировки на формы не влияют.
  LLM_CHECK_MSG(read.model == config, "описание вернуло другую конфигурацию: "
                                          << read.model.to_string()
                                          << " вместо " << config.to_string());
  llm::nn::Model restored(read.model, 1);

  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());

  const llm::Tensor after =
      restored.forward(ids, batch, seq).value().contiguous();
  LLM_CHECK_EQ(before.numel(), after.numel());
  float spread = 0.0f;
  for (int64_t i = 1; i < before.numel(); ++i) {
    spread = std::max(spread, std::fabs(before.data()[i] - before.data()[0]));
  }
  LLM_CHECK_MSG(spread > 1e-3f,
                "логиты почти одинаковы (" << spread << "): сверять нечего");
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "логит " << i << " разошёлся: " << before.data()[i]
                           << " против " << after.data()[i]);
  }
  std::remove(path);
}

}  // namespace

LLM_TEST(Hf, Qwen3MoeWeightsSurviveRoundTripThroughForeignLayout) {
  expect_round_trip(small_qwen3_moe(), "/tmp/llm_hf_qwen3_moe.safetensors", 2,
                    3);
}

LLM_TEST(Hf, Qwen2MoeWeightsSurviveRoundTripThroughForeignLayout) {
  // Шаг два: половина слоёв разреженная, половина плотная. Самый
  // содержательный случай — имена у двух видов FFN разные, и перепутать их
  // значит прочитать чужой тензор.
  expect_round_trip(small_qwen2_moe(), "/tmp/llm_hf_qwen2_moe.safetensors", 2,
                    3);
}

LLM_TEST(Hf, Qwen35MoeWeightsSurviveRoundTripThroughForeignLayout) {
  expect_round_trip(small_qwen35_moe(), "/tmp/llm_hf_qwen35_moe.safetensors", 2,
                    3);
}

LLM_TEST(Hf, WeightsImportStraightIntoAModelWithoutFloatMatrices) {
  // Импорт чужих весов сразу в квантованный вид: каждая матрица, прочитанная из
  // файла, квантуется на лету и float-копией модели не становится. Модель,
  // собранная так, обязана считать то же, что обычная модель, импортированная
  // как обычно и затем квантованная, — до бита: квантуют их одной функцией, и
  // перестановка каналов, транспонирование и имена при этом одни и те же.
  //
  // Две конфигурации: разреженная (роутер остаётся float) и гибридная с
  // линейным вниманием (beta и decay остаются float).
  // Третья — с СВЯЗАННЫМИ эмбеддингами: только там модель строит квантованную
  // выходную проекцию из таблицы после загрузки (finish_loading), и без неё
  // порча «импорт не вызвал finish_loading» проходила незамеченной — у обеих
  // прочих конфигураций отдельная голова.
  const llm::nn::ModelConfig configs[] = {small_qwen3_moe(), small_qwen35_moe(),
                                          small_llama()};
  const char* const paths[] = {"/tmp/llm_hf_direct_moe.safetensors",
                               "/tmp/llm_hf_direct_hybrid.safetensors",
                               "/tmp/llm_hf_direct_tied.safetensors"};
  for (int c = 0; c < 3; ++c) {
    const llm::nn::ModelConfig& config = configs[c];
    llm::nn::Model source(config, 4242);
    scatter_parameters(&source, 90210);
    llm::serialize::write_safetensors(
        paths[c], llm::serialize::export_hf_weights(&source));

    const HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
    const SafeTensors file = SafeTensors::load(paths[c]);

    llm::nn::Model reference(read.model, 1);
    llm::serialize::import_hf_weights(file, read, &reference);
    reference.pack_int8();

    llm::nn::Model only(read.model, 1, llm::nn::WeightStorage::kInt8Only);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(file, read, &only);
    LLM_CHECK(report.unused.empty());
    LLM_CHECK_EQ(report.values_copied, source.parameter_count());

    // Модель без float-матриц заметно меньше: иначе режим ничего не дал.
    LLM_CHECK_MSG(
        only.weight_bytes().float_bytes < reference.weight_bytes().float_bytes,
        "импорт в квантованный вид не убрал float-матриц");

    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache_reference(read.model, 1);
    llm::nn::KvCache cache_only(read.model, 1);
    bool anything_nonzero = false;
    for (int step = 0; step < 6; ++step) {
      const std::vector<int32_t> id(
          1, static_cast<int32_t>((step * 5 + 2) % read.model.vocab_size));
      const llm::Tensor a =
          reference
              .forward_last(id, 1, 1, cache_reference.length(),
                            &cache_reference)
              .value();
      const llm::Tensor b =
          only.forward_last(id, 1, 1, cache_only.length(), &cache_only).value();
      for (int64_t i = 0; i < a.numel(); ++i) {
        LLM_CHECK_MSG(a.data()[i] == b.data()[i],
                      "конфигурация " << c << ", шаг " << step << ", логит "
                                      << i << " разошёлся");
        anything_nonzero = anything_nonzero || a.data()[i] != 0.0f;
      }
    }
    LLM_CHECK_MSG(anything_nonzero, "логиты нулевые — сверять нечего");

    // Квантованная таблица эмбеддингов: чужая таблица embed_tokens приходит
    // построчно (словарь, hidden), и квантуется она по строкам, а не как
    // обычная матрица. Модель, собранная импортом напрямую, обязана совпасть до
    // бита с моделью, загруженной из float-чекпоинта того же импорта: так
    // проверяется именно путь HuggingFace -> слот таблицы, отдельно от самого
    // квантования.
    {
      llm::nn::Model tabled(read.model, 1,
                            llm::nn::WeightStorage::kInt8WithTable);
      const llm::serialize::HfImportReport table_report =
          llm::serialize::import_hf_weights(file, read, &tabled);
      LLM_CHECK(table_report.unused.empty());
      LLM_CHECK_EQ(table_report.values_copied, source.parameter_count());
      const std::string float_path = std::string(paths[c]) + ".llmw";
      llm::serialize::save_checkpoint(float_path, &reference, 0);
      llm::nn::Model from_file(read.model, 1,
                               llm::nn::WeightStorage::kInt8WithTable);
      llm::serialize::load_checkpoint(float_path, &from_file);
      llm::nn::KvCache cache_direct(read.model, 1);
      llm::nn::KvCache cache_file(read.model, 1);
      for (int step = 0; step < 4; ++step) {
        const std::vector<int32_t> id(
            1, static_cast<int32_t>((step * 5 + 3) % read.model.vocab_size));
        const llm::Tensor a =
            tabled.forward_last(id, 1, 1, cache_direct.length(), &cache_direct)
                .value();
        const llm::Tensor b =
            from_file.forward_last(id, 1, 1, cache_file.length(), &cache_file)
                .value();
        for (int64_t i = 0; i < a.numel(); ++i) {
          LLM_CHECK_MSG(a.data()[i] == b.data()[i],
                        "конфигурация " << c << ": импорт в квантованную "
                                        << "таблицу разошёлся с загрузкой из "
                                        << "файла, логит " << i);
        }
      }
      std::remove(float_path.c_str());
    }

    // И замыкание круга: импортированное записывается квантованным файлом и
    // читается обратно в такую же модель. Это тот самый конвейер import_hf ->
    // generate, пройденный целиком, а не по частям.
    const std::string saved = std::string(paths[c]) + ".llmq";
    llm::serialize::save_quantized_checkpoint(saved, &only, 0);
    llm::nn::Model reloaded(read.model, 1, llm::nn::WeightStorage::kInt8Only);
    llm::serialize::load_checkpoint(saved, &reloaded);
    llm::nn::KvCache cache_again(read.model, 1);
    llm::nn::KvCache cache_saved(read.model, 1);
    for (int step = 0; step < 4; ++step) {
      const std::vector<int32_t> id(
          1, static_cast<int32_t>((step * 3 + 1) % read.model.vocab_size));
      const llm::Tensor a =
          only.forward_last(id, 1, 1, cache_again.length(), &cache_again)
              .value();
      const llm::Tensor b =
          reloaded.forward_last(id, 1, 1, cache_saved.length(), &cache_saved)
              .value();
      for (int64_t i = 0; i < a.numel(); ++i) {
        LLM_CHECK_MSG(a.data()[i] == b.data()[i],
                      "конфигурация " << c << ": после записи на диск и "
                                      << "чтения логит " << i << " разошёлся");
      }
    }
    std::remove(saved.c_str());
    std::remove(paths[c]);
  }
}

LLM_TEST(Hf, SparseFfnNamesAreWhatTheirCodeExpects) {
  // Круговая проверка слепа к ошибке, сделанной ОДИНАКОВО при записи и при
  // чтении: перестановка сокращается, имя сокращается, и логиты сходятся. На
  // этом месте проект попадался трижды. Поэтому ожидаемые имена выписаны
  // здесь буквально, по их коду:
  //
  //   mlp.gate.weight                       — роутер
  //   (Qwen3MoeTopKRouter.weight,
  //                                           modeling_qwen3_moe.py:257)
  //   mlp.experts.{e}.gate_proj.weight      — вентиль SwiGLU эксперта e
  //   mlp.experts.{e}.up_proj.weight        — (имена из
  //   mlp.experts.{e}.down_proj.weight       conversion_mapping.py:1540-1554)
  //   mlp.shared_expert.{gate,up,down}_proj.weight — общий эксперт
  //   mlp.shared_expert_gate.weight         — его сигмоидный вентиль
  //
  // Главная ловушка здесь — слово gate. Оно означает ТРИ разные матрицы:
  // роутер (mlp.gate), вентиль SwiGLU внутри эксперта (gate_proj) и вентиль
  // общего эксперта (shared_expert_gate). Перепутать их легко, а последствие
  // тихое.
  llm::nn::ModelConfig config = small_qwen2_moe();
  config.n_layers = 2;
  config.moe_period = 1;  // оба слоя разреженные
  config.validate();

  llm::nn::Model model(config, 7);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&model);

  const char* const expected[] = {
      "model.layers.0.mlp.gate.weight",
      "model.layers.0.mlp.experts.0.gate_proj.weight",
      "model.layers.0.mlp.experts.0.up_proj.weight",
      "model.layers.0.mlp.experts.0.down_proj.weight",
      "model.layers.0.mlp.experts.1.gate_proj.weight",
      "model.layers.0.mlp.experts.2.down_proj.weight",
      "model.layers.0.mlp.shared_expert.gate_proj.weight",
      "model.layers.0.mlp.shared_expert.up_proj.weight",
      "model.layers.0.mlp.shared_expert.down_proj.weight",
      "model.layers.0.mlp.shared_expert_gate.weight",
      "model.layers.1.mlp.experts.2.up_proj.weight",
  };
  const std::size_t count = sizeof(expected) / sizeof(expected[0]);
  for (std::size_t i = 0; i < count; ++i) {
    bool found = false;
    for (std::size_t j = 0; j < exported.size(); ++j) {
      found = found || exported[j].name == expected[i];
    }
    LLM_CHECK_MSG(found, "в записи нет тензора " << expected[i]);
  }

  // И формы — тоже буквально. Их Linear(in, out) хранит вес как (out, in),
  // поэтому роутер это (экспертов, d_model), а вентиль общего эксперта —
  // (1, d_model). Ошибка в транспонировании роутера при одинаковых числах
  // прошла бы молча, поэтому числа здесь нарочно разные: экспертов 3, d_model
  // 24.
  const auto shape_of = [&exported](const std::string& name) {
    for (std::size_t j = 0; j < exported.size(); ++j) {
      if (exported[j].name == name) {
        return exported[j].value.shape();
      }
    }
    LLM_CHECK_MSG(false, "в записи нет тензора " << name);
    return llm::Shape();
  };
  LLM_CHECK(shape_of("model.layers.0.mlp.gate.weight") ==
            llm::Shape({config.moe_experts, config.d_model}));
  LLM_CHECK(shape_of("model.layers.0.mlp.shared_expert_gate.weight") ==
            llm::Shape({1, config.d_model}));
  LLM_CHECK(shape_of("model.layers.0.mlp.experts.0.gate_proj.weight") ==
            llm::Shape({config.moe_hidden, config.d_model}));
  LLM_CHECK(shape_of("model.layers.0.mlp.experts.0.down_proj.weight") ==
            llm::Shape({config.d_model, config.moe_hidden}));
  LLM_CHECK(shape_of("model.layers.0.mlp.shared_expert.up_proj.weight") ==
            llm::Shape({config.moe_shared_hidden, config.d_model}));

  // Плотного FFN в этой модели нет ни на одном слое, и его имён быть не
  // должно: иначе мы записали бы и то и другое, а прочитали бы одно.
  for (std::size_t j = 0; j < exported.size(); ++j) {
    LLM_CHECK_MSG(
        exported[j].name.find("mlp.gate_proj.weight") == std::string::npos,
        "в записи оказался плотный FFN: " << exported[j].name);
  }
}

LLM_TEST(Hf, ForeignLayoutRefusesSparseSchemesItCannotWrite) {
  // Чего чужое описание не выражает — то и записывать нельзя: прочитав такой
  // файл, мы получили бы другую модель, а круговая проверка этого не
  // заметила бы.
  {
    // Разреженного FFN у Llama не бывает.
    llm::nn::ModelConfig config = small_llama();
    config.moe_experts = 3;
    config.moe_experts_per_token = 1;
    config.moe_hidden = 16;
    config.moe_period = 1;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // У Qwen3-MoE общего эксперта нет вовсе.
    llm::nn::ModelConfig config = small_qwen3_moe();
    config.moe_shared_hidden = 16;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // А у Qwen2-MoE и Qwen3.5-MoE он есть всегда.
    llm::nn::ModelConfig config = small_qwen2_moe();
    config.moe_shared_hidden = 0;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // У Qwen3.5-MoE разреженный слой каждый.
    llm::nn::ModelConfig config = small_qwen35_moe();
    config.moe_period = 2;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // И нормировка весов роутера у него безусловна.
    llm::nn::ModelConfig config = small_qwen35_moe();
    config.moe_normalize_weights = false;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // Ширина плотного FFN у Qwen3.5-MoE в описании отсутствует, поэтому
    // расходиться с шириной эксперта ей нельзя.
    llm::nn::ModelConfig config = small_qwen35_moe();
    config.ffn_hidden = 48;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  }
  {
    // Окно у Qwen2-MoE задаётся через слой, у Qwen3-MoE — на все слои сразу;
    // ни то, ни другое нашей схемой не записывается.
    llm::nn::ModelConfig config = small_qwen2_moe();
    config.sliding_window = 4;
    config.full_attention_layers = 1;
    config.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));

    llm::nn::ModelConfig third = small_qwen3_moe();
    third.sliding_window = 4;
    third.full_attention_layers = 1;
    third.validate();
    LLM_EXPECT_THROWS(llm::serialize::hf_config_json(third));
  }
  // Сторожи непустоты: сами конфигурации обязаны записываться, иначе отказы
  // выше ничего не значили бы.
  llm::serialize::hf_config_json(small_qwen3_moe());
  llm::serialize::hf_config_json(small_qwen2_moe());
  llm::serialize::hf_config_json(small_qwen35_moe());
}

LLM_TEST(Hf, Qwen3MoeWindowOnEveryLayerRoundTrips) {
  // Окно, включённое на все слои сразу, — единственная схема окна, которую
  // Qwen3-MoE выражает. Она обязана проходить круговую проверку, иначе отказы
  // на прочих схемах выглядели бы запретом окна вообще.
  llm::nn::ModelConfig config = small_qwen3_moe();
  config.sliding_window = 3;
  config.full_attention_layers = 0;
  config.validate();
  expect_round_trip(config, "/tmp/llm_hf_qwen3_moe_window.safetensors", 2, 4);
}

LLM_TEST(Hf, SparseFfnKeepsEachExpertWithItsOwnNumber) {
  // Соответствие номеров: наш эксперт e обязан стать их экспертом e, а
  // столбец e веса роутера — их строкой e. Круговая проверка этого НЕ ловит:
  // перестановка номеров, сделанная одинаково при записи и при чтении,
  // сокращается, и логиты сходятся. А модель при этом считала бы не то —
  // роутер выбирал бы эксперта по одному номеру, а веса брались бы по
  // другому.
  //
  // Поэтому эксперты здесь помечены: все веса эксперта e заполнены числом
  // e + 1, а столбец e роутера — числом 100 + e. Ожидаемое выписано по номеру,
  // а не получено тем же кодом.
  llm::nn::ModelConfig config = small_qwen3_moe();
  config.n_layers = 1;
  config.moe_experts = 4;
  config.validate();

  llm::nn::Model model(config, 11);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  const auto fill = [&params](const std::string& name, float value) {
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == name) {
        llm::Tensor& weight = params[i].value->value();
        for (int64_t j = 0; j < weight.numel(); ++j) {
          weight.data()[j] = value;
        }
        return;
      }
    }
    LLM_CHECK_MSG(false, "в модели нет параметра " << name);
  };

  for (int64_t expert = 0; expert < config.moe_experts; ++expert) {
    std::ostringstream prefix;
    prefix << "block.0.moe.expert" << expert << ".";
    fill(prefix.str() + "gate.weight", static_cast<float>(expert + 1));
    fill(prefix.str() + "up.weight", static_cast<float>(expert + 1));
    fill(prefix.str() + "down.weight", static_cast<float>(expert + 1));
  }
  // Вес роутера у нас (d_model, экспертов): столбец — это эксперт.
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name != "block.0.moe.router.weight") {
      continue;
    }
    llm::Tensor& weight = params[i].value->value();
    LLM_CHECK(weight.shape() ==
              llm::Shape({config.d_model, config.moe_experts}));
    for (int64_t row = 0; row < weight.dim(0); ++row) {
      for (int64_t column = 0; column < weight.dim(1); ++column) {
        weight(row, column) = static_cast<float>(100 + column);
      }
    }
  }

  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&model);
  const auto find = [&exported](const std::string& name) {
    for (std::size_t j = 0; j < exported.size(); ++j) {
      if (exported[j].name == name) {
        return exported[j].value;
      }
    }
    LLM_CHECK_MSG(false, "в записи нет тензора " << name);
    return llm::Tensor();
  };

  const char* const matrices[3] = {"gate_proj.weight", "up_proj.weight",
                                   "down_proj.weight"};
  for (int64_t expert = 0; expert < config.moe_experts; ++expert) {
    for (int m = 0; m < 3; ++m) {
      std::ostringstream name;
      name << "model.layers.0.mlp.experts." << expert << "." << matrices[m];
      const llm::Tensor value = find(name.str());
      for (int64_t j = 0; j < value.numel(); ++j) {
        LLM_CHECK_MSG(value.data()[j] == static_cast<float>(expert + 1),
                      name.str()
                          << ": элемент " << j << " равен " << value.data()[j]
                          << ", а эксперт помечен " << expert + 1
                          << " — номера экспертов переставлены");
      }
    }
  }

  // Роутер: их строка e обязана быть нашим столбцом e, то есть заполнена
  // числом 100 + e.
  const llm::Tensor router = find("model.layers.0.mlp.gate.weight");
  LLM_CHECK(router.shape() == llm::Shape({config.moe_experts, config.d_model}));
  for (int64_t expert = 0; expert < config.moe_experts; ++expert) {
    for (int64_t column = 0; column < config.d_model; ++column) {
      LLM_CHECK_MSG(router(expert, column) == static_cast<float>(100 + expert),
                    "строка " << expert << " роутера равна "
                              << router(expert, column) << ", а ожидалось "
                              << 100 + expert
                              << ": либо транспонирование не то, либо номера "
                                 "экспертов переставлены");
    }
  }

  // И обратно: чтение обязано вернуть метки на свои места.
  const std::string path = "/tmp/llm_hf_moe_numbering.safetensors";
  llm::serialize::write_safetensors(path, exported);
  const HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  llm::serialize::import_hf_weights(file, read, &restored);
  std::remove(path.c_str());

  std::vector<llm::nn::NamedParameter> back = restored.parameters();
  for (int64_t expert = 0; expert < config.moe_experts; ++expert) {
    std::ostringstream name;
    name << "block.0.moe.expert" << expert << ".gate.weight";
    bool checked = false;
    for (std::size_t i = 0; i < back.size(); ++i) {
      if (back[i].name != name.str()) {
        continue;
      }
      const llm::Tensor& weight = back[i].value->value();
      for (int64_t j = 0; j < weight.numel(); ++j) {
        LLM_CHECK_MSG(weight.data()[j] == static_cast<float>(expert + 1),
                      name.str() << " после чтения равен " << weight.data()[j]
                                 << " вместо " << expert + 1);
      }
      checked = true;
    }
    LLM_CHECK(checked);
  }
}

// --- Растяжение позиций в чужих описаниях ---

LLM_TEST(Hf, ReadsRopeScalingUnderBothNames) {
  // Поле у них одно, а имён у него два: rope_parameters — нынешнее,
  // rope_scaling — прежнее. И ключ приёма тоже двойной: rope_type и type.
  // Все четыре сочетания обязаны читаться одинаково.
  const std::string head =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,";
  const char* const variants[4] = {
      "\"rope_parameters\":{\"rope_type\":\"linear\",\"factor\":4.0}}",
      "\"rope_parameters\":{\"type\":\"linear\",\"factor\":4.0}}",
      "\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":4.0}}",
      "\"rope_scaling\":{\"type\":\"linear\",\"factor\":4.0}}",
  };
  for (int i = 0; i < 4; ++i) {
    const HfConfig config =
        llm::serialize::parse_hf_config(head + variants[i], "п", 64);
    LLM_CHECK_MSG(config.model.rope_scaling == llm::ops::RopeScaling::kLinear,
                  "вариант " << i << ": приём прочитан не тот");
    LLM_EXPECT_NEAR(config.model.rope_scaling_factor, 4.0, 1e-9);
    // Поворот остался прежним: растяжение меняет лестницу частот, а не theta.
    LLM_EXPECT_NEAR(config.model.rope_theta, 500000.0, 1.0);
    config.model.validate();
  }

  // Оба имени сразу — отказ: какое из двух описаний настоящее, решать не нам.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      head + "\"rope_parameters\":{\"rope_type\":\"linear\",\"factor\":4.0},"
             "\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":4.0}}",
      "п", 64));
}

LLM_TEST(Hf, YarnTakesTheTrainedWindowFromTheFileNotFromOurs) {
  // Самая опасная ловушка этого этапа. Обученное окно — это ИХ
  // max_position_embeddings, а не наше max_seq_len: наше задаётся снаружи и
  // бывает втрое короче. Возьми мы своё, границы перехода посчитались бы по
  // совершенно другому числу, веса встали бы, а модель считала бы не то.
  const std::string text =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,"
      "\"max_position_embeddings\":131072,"
      "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}";
  // Наше окно здесь 512 — нарочно не равно ни 131072, ни чему-либо из файла.
  const HfConfig config = llm::serialize::parse_hf_config(text, "п", 512);
  LLM_CHECK(config.model.rope_scaling == llm::ops::RopeScaling::kYarn);
  LLM_CHECK_EQ(config.model.rope_original_max_position,
               static_cast<int64_t>(131072));
  LLM_CHECK_EQ(config.model.max_seq_len, static_cast<int64_t>(512));
  config.model.validate();

  // Своё поле главнее max_position_embeddings — так подставляют они.
  const std::string explicit_window =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,"
      "\"max_position_embeddings\":131072,"
      "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
      "\"original_max_position_embeddings\":8192}}";
  const HfConfig from_field =
      llm::serialize::parse_hf_config(explicit_window, "п", 512);
  LLM_CHECK_EQ(from_field.model.rope_original_max_position,
               static_cast<int64_t>(8192));

  // Без обоих полей читать нечего, и это отказ, а не догадка.
  const std::string nothing =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,"
      "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}";
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(nothing, "п", 512));
}

LLM_TEST(Hf, RopeScalingRefusesMixedAndUnknownSchemes) {
  const std::string head =
      "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":32,"
      "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,"
      "\"max_position_embeddings\":8192,";
  const auto refuse = [&head](const std::string& rope) {
    LLM_EXPECT_THROWS(
        llm::serialize::parse_hf_config(head + rope + "}", "п", 512));
  };

  // Числа одного приёма при другом приёме — отказ: они ни на что не влияют, и
  // принять файл значило бы отдать автору не ту модель, на которую он
  // рассчитывал.
  refuse(
      "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
      "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0}");
  refuse(
      "\"rope_parameters\":{\"rope_type\":\"llama3\",\"factor\":8.0,"
      "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,"
      "\"beta_fast\":32.0}");
  refuse(
      "\"rope_parameters\":{\"rope_type\":\"linear\",\"factor\":4.0,"
      "\"beta_slow\":1.0}");
  // llama3 без границ не посчитается.
  refuse("\"rope_parameters\":{\"rope_type\":\"llama3\",\"factor\":8.0}");
  // Приём без множителя — тоже.
  refuse("\"rope_parameters\":{\"rope_type\":\"yarn\"}");
  // Неизвестные приёмы, каждый со своим объяснением.
  refuse("\"rope_parameters\":{\"rope_type\":\"dynamic\",\"factor\":4.0}");
  refuse("\"rope_parameters\":{\"rope_type\":\"longrope\",\"factor\":4.0}");
  refuse("\"rope_parameters\":{\"rope_type\":\"proportional\",\"factor\":4.0}");
  // Отказ от округления границ у YaRN не реализован.
  refuse(
      "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
      "\"truncate\":false}");
  // Числа растяжения при обычном повороте ни на что не влияют.
  refuse("\"rope_parameters\":{\"rope_theta\":10000.0,\"factor\":4.0}");

  // Сторожи непустоты: сами описания обязаны читаться, иначе отказы выше
  // ничего не значат.
  const HfConfig yarn = llm::serialize::parse_hf_config(
      head +
          "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
          "\"beta_fast\":16.0,\"attention_factor\":1.25}}",
      "п", 512);
  LLM_CHECK(yarn.model.rope_scaling == llm::ops::RopeScaling::kYarn);
  LLM_EXPECT_NEAR(yarn.model.rope_beta_fast, 16.0, 1e-9);
  LLM_EXPECT_NEAR(yarn.model.rope_attention_factor, 1.25, 1e-9);
  yarn.model.validate();

  const HfConfig llama = llm::serialize::parse_hf_config(
      head +
          "\"rope_parameters\":{\"rope_type\":\"llama3\",\"factor\":8.0,"
          "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0}}",
      "п", 512);
  LLM_CHECK(llama.model.rope_scaling == llm::ops::RopeScaling::kLlama3);
  LLM_EXPECT_NEAR(llama.model.rope_low_freq_factor, 1.0, 1e-9);
  LLM_EXPECT_NEAR(llama.model.rope_high_freq_factor, 4.0, 1e-9);
  llama.model.validate();
}

LLM_TEST(Hf, RopeScalingSurvivesRoundTripThroughForeignLayout) {
  // Круговая проверка на всех трёх приёмах: растяжение не меняет ни одного
  // веса, зато меняет ответы, и потерять его молча нельзя.
  llm::nn::ModelConfig linear = small_llama();
  linear.rope_scaling = llm::ops::RopeScaling::kLinear;
  linear.rope_scaling_factor = 4.0f;
  linear.validate();

  llm::nn::ModelConfig yarn = small_llama();
  yarn.rope_scaling = llm::ops::RopeScaling::kYarn;
  yarn.rope_scaling_factor = 4.0f;
  yarn.rope_original_max_position = 2048;
  yarn.rope_beta_fast = 16.0f;
  yarn.rope_attention_factor = 1.25f;
  yarn.validate();

  llm::nn::ModelConfig llama3 = small_llama();
  llama3.rope_scaling = llm::ops::RopeScaling::kLlama3;
  llama3.rope_scaling_factor = 8.0f;
  llama3.rope_original_max_position = 8192;
  llama3.rope_low_freq_factor = 1.0f;
  llama3.rope_high_freq_factor = 4.0f;
  llama3.validate();

  const llm::nn::ModelConfig* const variants[3] = {&linear, &yarn, &llama3};
  const char* const paths[3] = {"/tmp/llm_hf_rope_linear.safetensors",
                                "/tmp/llm_hf_rope_yarn.safetensors",
                                "/tmp/llm_hf_rope_llama3.safetensors"};
  for (int i = 0; i < 3; ++i) {
    const llm::nn::ModelConfig& config = *variants[i];
    const HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
    LLM_CHECK_MSG(read.model == config,
                  "вариант " << i << ": описание вернуло другую конфигурацию: "
                             << read.model.to_string() << " вместо "
                             << config.to_string());
    expect_round_trip(config, paths[i], 2, 3);
  }
}

LLM_TEST(Hf, YarnMagnitudeChangesTheAnswers) {
  // Множитель YaRN — единственное в растяжении, что меняет не углы, а ДЛИНУ
  // повёрнутого вектора. Круговая проверка его не ловит: он применяется
  // одинаково при записи и при чтении, и логиты сходятся. Поэтому сравниваются
  // две модели, различающиеся ТОЛЬКО множителем.
  llm::nn::ModelConfig base = small_llama();
  base.rope_scaling = llm::ops::RopeScaling::kYarn;
  base.rope_scaling_factor = 4.0f;
  base.rope_original_max_position = 2048;
  base.validate();

  llm::nn::ModelConfig louder = base;
  // Выведенный множитель здесь 0.1 * ln(4) + 1 = 1.139; заданный ставим заметно
  // другим, чтобы разница была видна.
  louder.rope_attention_factor = 2.0f;
  louder.validate();

  llm::nn::Model first(base, 555);
  llm::nn::Model second(louder, 555);
  scatter_parameters(&first, 31337);
  scatter_parameters(&second, 31337);

  const std::vector<int32_t> ids = {2, 6, 1, 9, 4, 7, 3, 5};
  const llm::Tensor quiet = first.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor loud = second.forward(ids, 1, 8).value().contiguous();
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t i = 0; i < quiet.numel(); ++i) {
    const double difference =
        std::fabs(static_cast<double>(loud.data()[i]) - quiet.data()[i]);
    worst = difference > worst ? difference : worst;
    const double from_first =
        std::fabs(static_cast<double>(quiet.data()[i]) - quiet.data()[0]);
    spread = from_first > spread ? from_first : spread;
  }
  LLM_CHECK_MSG(spread > 1e-3, "логиты почти одинаковы: сравнивать нечего");
  LLM_CHECK_MSG(worst > 0.01 * spread,
                "множитель YaRN изменил логиты на "
                    << worst << " при разбросе " << spread
                    << ": он прочитан, но до поворота не доходит");
}

LLM_TEST(Hf, RopeScalingChangesTheAnswers) {
  // Сторож непустоты для всего этапа: растяжение обязано что-то менять. Иначе
  // круговая проверка выше сверяла бы модель, у которой поле прочитано, но ни
  // на что не влияет.
  llm::nn::ModelConfig plain = small_llama();
  plain.validate();
  llm::nn::ModelConfig stretched = plain;
  stretched.rope_scaling = llm::ops::RopeScaling::kLinear;
  stretched.rope_scaling_factor = 8.0f;
  stretched.validate();

  llm::nn::Model first(plain, 777);
  llm::nn::Model second(stretched, 777);
  // Веса одинаковы: зерно одно, а растяжение весов не добавляет. Раздаются они
  // пошире обычной инициализации — иначе и логиты, и разница между ними
  // оказываются порядка 1e-4, и сравнивать было бы нечего.
  scatter_parameters(&first, 2024);
  scatter_parameters(&second, 2024);
  LLM_CHECK_EQ(first.parameter_count(), second.parameter_count());

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8};
  const llm::Tensor without = first.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor with = second.forward(ids, 1, 8).value().contiguous();
  LLM_CHECK_EQ(without.numel(), with.numel());
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t i = 0; i < without.numel(); ++i) {
    const double difference =
        std::fabs(static_cast<double>(with.data()[i]) - without.data()[i]);
    worst = difference > worst ? difference : worst;
    const double from_first =
        std::fabs(static_cast<double>(without.data()[i]) - without.data()[0]);
    spread = from_first > spread ? from_first : spread;
  }
  // Сравнение относительное: абсолютный порог здесь означал бы требование к
  // масштабу логитов, а не к действию растяжения.
  LLM_CHECK_MSG(spread > 1e-3, "логиты почти одинаковы: сравнивать нечего");
  LLM_CHECK_MSG(worst > 0.01 * spread, "растяжение изменило логиты на "
                                           << worst << " при разбросе "
                                           << spread
                                           << ": поле прочитано, но "
                                              "почти ни на что не "
                                              "влияет");
}

namespace {

// Возвращает прежний бюджет порции при выходе: упавший посередине тест не
// должен оставить крошечный бюджет следующим.
struct ChunkBudget {
  explicit ChunkBudget(int64_t values)
      : previous(llm::nn::set_weight_chunk_values(values)) {}
  ~ChunkBudget() { llm::nn::set_weight_chunk_values(previous); }
  int64_t previous;
};

std::vector<char> file_bytes(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
}

}  // namespace

LLM_TEST(Hf, ImportStreamsRowsOfTheTableAndTheHeadInChunks) {
  // Таблица и несвязанная выходная голова приходят из файла как (строки,
  // столбцы) и читаются порциями строк. Результат обязан совпасть до байта с
  // чтением одним куском — для обоих режимов квантования и всех трёх
  // конфигураций (в третьей эмбеддинги связаны, головы нет).
  const llm::nn::ModelConfig configs[] = {small_qwen3_moe(), small_qwen35_moe(),
                                          small_llama()};
  const llm::nn::WeightStorage modes[] = {
      llm::nn::WeightStorage::kInt8Only,
      llm::nn::WeightStorage::kInt8WithTable};
  int64_t streamed_in_total = 0;
  for (int c = 0; c < 3; ++c) {
    const std::string path =
        "/tmp/llm_hf_stream_" + std::to_string(c) + ".safetensors";
    llm::nn::Model source(configs[c], 4242);
    scatter_parameters(&source, 777 + c);
    llm::serialize::write_safetensors(
        path, llm::serialize::export_hf_weights(&source));
    const HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(configs[c]), "своё",
        configs[c].max_seq_len);
    const SafeTensors file = SafeTensors::load(path);

    for (int m = 0; m < 2; ++m) {
      const auto import_and_save = [&](int64_t budget, const char* out) {
        const ChunkBudget guard(budget);
        llm::nn::Model model(read.model, 1, modes[m]);
        const char* const watched[] = {"token_embedding", "lm_head.weight"};
        int64_t before[2];
        for (int w = 0; w < 2; ++w) {
          before[w] = llm::nn::weight_chunks_received(watched[w]);
        }
        llm::serialize::import_hf_weights(file, read, &model);
        // Порции считаются по слотам таблицы и головы: если слот квантован,
        // он принял ровно ceil(строк / шаг) порций, если нет (float-таблица в
        // режиме kInt8Only, связанные эмбеддинги без головы) — ни одной. Без
        // счёта порча «читать целиком» давала бы те же байты.
        const std::vector<llm::nn::NamedParameter> slots = model.weight_slots();
        int64_t counted = 0;
        for (int w = 0; w < 2; ++w) {
          int64_t expected = 0;
          for (std::size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].name == watched[w] && slots[i].quantized != nullptr) {
              const int64_t step = llm::nn::weight_rows_per_chunk(slots[i]);
              expected = (slots[i].width + step - 1) / step;
            }
          }
          LLM_CHECK_MSG(
              llm::nn::weight_chunks_received(watched[w]) - before[w] ==
                  expected,
              "конфигурация "
                  << c << ", режим " << m << ", слот " << watched[w]
                  << ": порций "
                  << llm::nn::weight_chunks_received(watched[w]) - before[w]
                  << " вместо " << expected);
          counted += expected;
        }
        LLM_CHECK_MSG(budget > 1000 || counted == 0 || counted > 2,
                      "бюджет не дробит строки — сверять нечего");
        if (budget <= 1000) {
          streamed_in_total += counted;
        }
        llm::serialize::save_quantized_checkpoint(out, &model, 0);
        return file_bytes(out);
      };
      const std::vector<char> whole =
          import_and_save(int64_t(1) << 30, "/tmp/llm_hf_stream_whole.llmq");
      const std::vector<char> pieces =
          import_and_save(100, "/tmp/llm_hf_stream_pieces.llmq");
      LLM_CHECK_MSG(!whole.empty() && whole == pieces,
                    "конфигурация " << c << ", режим " << m
                                    << ": порционный импорт разошёлся с целым");
    }
    std::remove(path.c_str());
  }
  LLM_CHECK_MSG(streamed_in_total > 0, "ни один слот не читался порциями");
  std::remove("/tmp/llm_hf_stream_whole.llmq");
  std::remove("/tmp/llm_hf_stream_pieces.llmq");
}

LLM_TEST(Hf, StreamedRowsRefuseAFileWithADifferentNumberOfRows) {
  // Порции проверяют лишь длину строки, а число строк в файле иначе осталось бы
  // незамеченным: недостающие строки дали бы нулевые столбцы без единого
  // сообщения, лишние остались бы непрочитанными. Поэтому форму файла сверяет
  // сам перенос. Здесь словарь конфигурации на единицу больше файлового.
  const llm::nn::ModelConfig config = small_qwen3_moe();
  const std::string path = "/tmp/llm_hf_stream_shape.safetensors";
  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 5);
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  read.model.vocab_size += 1;
  const SafeTensors file = SafeTensors::load(path);
  llm::nn::Model model(read.model, 1, llm::nn::WeightStorage::kInt8WithTable);
  bool refused = false;
  try {
    llm::serialize::import_hf_weights(file, read, &model);
  } catch (const std::exception& error) {
    refused =
        std::string(error.what()).find("форма в файле не") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "файл с другим числом строк не отвергнут по форме");
  std::remove(path.c_str());
}

// --- Gemma ---------------------------------------------------------------

namespace {

// Первая Gemma: две нормировки, GeGLU, MQA и размерность головы 8 при
// делении 6 — чтобы забытый head_dim выдал себя формой весов.
llm::nn::ModelConfig small_gemma() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 1;
  config.attention_head_dim = 8;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.ffn = llm::nn::FfnKind::kGeGlu;
  config.zero_centered_norm = true;
  config.scale_embeddings = true;
  config.norm_eps = 1e-6f;
  config.validate();
  return config;
}

// Gemma 2: сэндвич, масштаб внимания не по головам, оба предела, окно через
// слой.
llm::nn::ModelConfig small_gemma2() {
  llm::nn::ModelConfig config = small_gemma();
  config.n_layers = 4;
  config.sandwich_norm = true;
  config.query_pre_attn_scalar = 7.0f;
  config.attn_logit_softcap = 40.0f;
  config.final_logit_softcap = 25.0f;
  config.sliding_window = 3;
  config.sliding_window_period = 2;
  config.validate();
  return config;
}

// Gemma 2 без пределов и без окна: «ничего не включено» обязано записываться
// явно, иначе чтение подставит значения по умолчанию их класса (50 и 30).
llm::nn::ModelConfig small_gemma2_plain() {
  llm::nn::ModelConfig config = small_gemma();
  config.sandwich_norm = true;
  config.validate();
  return config;
}

// Gemma 3: нормировка запросов с ключами, окно «две из трёх», своё основание у
// слоёв с окном и растяжение у глобальных.
llm::nn::ModelConfig small_gemma3() {
  llm::nn::ModelConfig config = small_gemma2();
  config.attn_logit_softcap = 0.0f;
  config.final_logit_softcap = 0.0f;
  config.qk_norm = true;
  config.sliding_window_period = 3;
  config.rope_theta = 5000.0f;
  config.rope_local_theta = 100.0f;
  config.rope_scaling = llm::ops::RopeScaling::kLinear;
  config.rope_scaling_factor = 4.0f;
  config.validate();
  return config;
}

// Gemma 3, у которой локальное основание ВЫЧИСЛЕНО равным общему, но растяжение
// есть: нулём такое основание записывать нельзя, потому что ноль у нас означает
// «растяжение и у локальных слоёв тоже».
llm::nn::ModelConfig small_gemma3_same_theta() {
  llm::nn::ModelConfig config = small_gemma3();
  config.rope_local_theta = config.rope_theta;
  config.validate();
  return config;
}

std::vector<llm::nn::ModelConfig> gemma_configs() {
  return {small_gemma(), small_gemma2(), small_gemma2_plain(), small_gemma3(),
          small_gemma3_same_theta()};
}

}  // namespace

LLM_TEST(Hf, GeneratedGemmaConfigsAreReadBackWhole) {
  // Каждое описание читается в ТУ ЖЕ конфигурацию целиком, а не по выбранным
  // полям. Конфигурация без пределов и окна важна отдельно: у Gemma 2 поле,
  // пропущенное в файле, означает 50 и 30, а не «нет».
  const char* const architectures[] = {"GemmaForCausalLM", "Gemma2ForCausalLM",
                                       "Gemma2ForCausalLM", "Gemma3ForCausalLM",
                                       "Gemma3ForCausalLM"};
  const std::vector<llm::nn::ModelConfig> configs = gemma_configs();
  for (std::size_t c = 0; c < configs.size(); ++c) {
    const HfConfig parsed = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(configs[c]), "своё",
        configs[c].max_seq_len);
    LLM_CHECK_MSG(parsed.model == configs[c],
                  "конфигурация " << c << " прочиталась другой: "
                                  << parsed.model.to_string() << " против "
                                  << configs[c].to_string());
    LLM_CHECK(parsed.tie_embeddings);
    LLM_CHECK_EQ(parsed.architecture, std::string(architectures[c]));
  }
}

LLM_TEST(Hf, GemmaWeightsSurviveRoundTripThroughForeignLayout) {
  // Сквозная проверка: запись в чужой раскладке, чтение обратно, логиты
  // побитово те же. Круговая проверка не ловит перепутанные пары имён
  // (post_attention_layernorm у сэндвича и у Llama — разные места): их
  // проверяет тест имён ниже.
  const std::vector<llm::nn::ModelConfig> configs = gemma_configs();
  for (std::size_t c = 0; c < configs.size(); ++c) {
    const llm::nn::ModelConfig& config = configs[c];
    llm::nn::Model source(config, 4242);
    scatter_parameters(&source, 777 + static_cast<std::uint32_t>(c));
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
    const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

    const std::string path = "/tmp/llm_hf_gemma_roundtrip.safetensors";
    llm::serialize::write_safetensors(
        path, llm::serialize::export_hf_weights(&source));
    const HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
    llm::nn::Model restored(read.model, 1);
    const SafeTensors file = SafeTensors::load(path);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(file, read, &restored);
    LLM_CHECK(report.unused.empty());
    LLM_CHECK_EQ(report.values_copied, source.parameter_count());

    const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
    float spread = 0.0f;
    for (int64_t i = 1; i < before.numel(); ++i) {
      spread = std::max(spread, std::fabs(before.data()[i] - before.data()[0]));
    }
    LLM_CHECK_MSG(spread > 1e-3f, "конфигурация " << c
                                                  << ": логиты почти "
                                                     "одинаковы");
    for (int64_t i = 0; i < before.numel(); ++i) {
      LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                    "конфигурация " << c << ", логит " << i << " разошёлся");
    }
    std::remove(path.c_str());
  }
}

LLM_TEST(Hf, GemmaTensorNamesAreTheirsAndSandwichNormsLandInTheRightPlaces) {
  // Имена тензоров и соответствие нормировок выписаны из modeling_gemma.py,
  // modeling_gemma2.py и modeling_gemma3.py: в слое Gemma 2 и 3 четыре
  // нормировки, причём post_attention_layernorm стоит ПОСЛЕ внимания (а у
  // Llama то же имя — перед FFN), и перед FFN у них pre_feedforward_layernorm.
  // Сравнивается с весами нашей модели напрямую, а не через обратное чтение:
  // там перепутанная пара имён сократилась бы.
  llm::nn::Model sandwich(small_gemma2(), 11);
  scatter_parameters(&sandwich, 31);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&sandwich);
  const auto find = [&](const std::string& name) -> const llm::Tensor& {
    for (std::size_t i = 0; i < exported.size(); ++i) {
      if (exported[i].name == name) {
        return exported[i].value;
      }
    }
    LLM_CHECK_MSG(false, "нет тензора " << name);
    return exported[0].value;
  };
  std::vector<llm::nn::NamedParameter> ours = sandwich.parameters();
  const auto mine = [&](const std::string& name) -> const llm::Tensor& {
    for (std::size_t i = 0; i < ours.size(); ++i) {
      if (ours[i].name == name) {
        return ours[i].value->value();
      }
    }
    LLM_CHECK_MSG(false, "нет параметра " << name);
    return ours[0].value->value();
  };
  const std::string pairs[][2] = {
      {"block.1.attention_norm.weight",
       "model.layers.1.input_layernorm.weight"},
      {"block.1.attention_post_norm.weight",
       "model.layers.1.post_attention_layernorm.weight"},
      {"block.1.mlp_norm.weight",
       "model.layers.1.pre_feedforward_layernorm.weight"},
      {"block.1.mlp_post_norm.weight",
       "model.layers.1.post_feedforward_layernorm.weight"},
      {"final_norm.weight", "model.norm.weight"},
  };
  for (std::size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
    const llm::Tensor& a = mine(pairs[i][0]);
    const llm::Tensor& b = find(pairs[i][1]);
    LLM_CHECK_EQ(a.numel(), b.numel());
    for (int64_t k = 0; k < a.numel(); ++k) {
      LLM_CHECK_MSG(a.data()[k] == b.data()[k],
                    pairs[i][0] << " -> " << pairs[i][1] << ", элемент " << k);
    }
  }
  // Сторож: четыре нормировки слоя различаются между собой (иначе пары
  // выше сходились бы при любой перестановке).
  LLM_CHECK(mine("block.1.attention_post_norm.weight").data()[0] !=
            mine("block.1.mlp_norm.weight").data()[0]);
  // Связанные эмбеддинги: головы нет.
  for (std::size_t i = 0; i < exported.size(); ++i) {
    LLM_CHECK(exported[i].name != "lm_head.weight");
  }

  // Первая Gemma: две нормировки на слой, и post_attention_layernorm — это
  // нормировка ПЕРЕД FFN, как у Llama.
  llm::nn::Model first(small_gemma(), 12);
  scatter_parameters(&first, 32);
  const std::vector<NamedTensor> first_exported =
      llm::serialize::export_hf_weights(&first);
  bool found_post_attention = false;
  for (std::size_t i = 0; i < first_exported.size(); ++i) {
    LLM_CHECK(first_exported[i].name.find("pre_feedforward") ==
              std::string::npos);
    LLM_CHECK(first_exported[i].name.find("post_feedforward") ==
              std::string::npos);
    if (first_exported[i].name ==
        "model.layers.0.post_attention_layernorm.weight") {
      found_post_attention = true;
      std::vector<llm::nn::NamedParameter> first_ours = first.parameters();
      for (std::size_t k = 0; k < first_ours.size(); ++k) {
        if (first_ours[k].name == "block.0.mlp_norm.weight") {
          LLM_CHECK(first_ours[k].value->value().data()[0] ==
                    first_exported[i].value.data()[0]);
        }
      }
    }
  }
  LLM_CHECK(found_post_attention);
}

LLM_TEST(Hf, GemmaQkNormWeightsArePermutedLikeTheirProjectionRows) {
  // У Gemma 3 вес нормировки запросов — вектор по каналам головы, и строки
  // проекции мы переставляем (половинки -> пары), значит и вектор тоже: тот же
  // довод, что для Qwen3. Круговая проверка пропуск перестановки сокращает, и
  // поэтому ожидаемое выписано вручную: наш канал 2i — их i, наш 2i+1 — их
  // i + half.
  const llm::nn::ModelConfig config = small_gemma3();
  llm::nn::Model model(config, 21);
  scatter_parameters(&model, 41);
  std::vector<llm::nn::NamedParameter> ours = model.parameters();
  const llm::Tensor* query_norm = nullptr;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    if (ours[i].name == "block.0.attention.query_norm") {
      query_norm = &ours[i].value->value();
    }
  }
  LLM_CHECK(query_norm != nullptr);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&model);
  const llm::Tensor* theirs = nullptr;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "model.layers.0.self_attn.q_norm.weight") {
      theirs = &exported[i].value;
    }
  }
  LLM_CHECK(theirs != nullptr);
  const int64_t head_dim = config.head_dim();
  LLM_CHECK_EQ(head_dim, static_cast<int64_t>(8));
  LLM_CHECK_EQ(theirs->numel(), head_dim);
  for (int64_t i = 0; i < head_dim / 2; ++i) {
    LLM_CHECK_MSG(
        query_norm->data()[2 * i] == theirs->data()[i] &&
            query_norm->data()[2 * i + 1] == theirs->data()[i + head_dim / 2],
        "пара " << i);
  }
  LLM_CHECK(query_norm->data()[0] != query_norm->data()[1]);
}

LLM_TEST(Hf, GemmaConfigDefaultsFollowTheirClasses) {
  // Файлы Gemma часто опускают поля, и их смысл тогда определяется значением по
  // умолчанию КЛАССА (configuration_gemma2.py:86-93, configuration_gemma3.py).
  // Здесь JSON собран вручную по этим классам, а не взят из настоящего
  // выпуска (config.json чужих моделей не читались).
  const std::string head =
      "{\"vocab_size\": 40, \"hidden_size\": 32, \"num_hidden_layers\": 6, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"rms_norm_eps\": 1e-6, "
      "\"max_position_embeddings\": 64, \"head_dim\": 8, ";
  const auto parse = [&](const std::string& body) {
    return llm::serialize::parse_hf_config(head + body + "}", "ручной", 16);
  };

  // Gemma 2 без полей: связанные эмбеддинги, пределы 50 и 30, окно 4096 при
  // чередовании через слой, масштаб внимания 256.
  const HfConfig g2 = parse("\"model_type\": \"gemma2\"");
  LLM_CHECK(g2.tie_embeddings);
  LLM_CHECK_EQ(g2.model.attn_logit_softcap, 50.0f);
  LLM_CHECK_EQ(g2.model.final_logit_softcap, 30.0f);
  LLM_CHECK_EQ(g2.model.sliding_window, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(g2.model.sliding_window_period, static_cast<int64_t>(2));
  LLM_CHECK_EQ(g2.model.query_pre_attn_scalar, 256.0f);
  LLM_CHECK(g2.model.sandwich_norm && g2.model.scale_embeddings &&
            g2.model.zero_centered_norm && !g2.model.qk_norm);
  LLM_CHECK(g2.model.ffn == llm::nn::FfnKind::kGeGlu);
  LLM_CHECK_EQ(g2.model.rope_theta, 10000.0f);

  // null — «выключено», а не «по умолчанию».
  const HfConfig g2_off = parse(
      "\"model_type\": \"gemma2\", \"attn_logit_softcapping\": null, "
      "\"final_logit_softcapping\": null, \"sliding_window\": null, "
      "\"layer_types\": [\"full_attention\", \"full_attention\", "
      "\"full_attention\", \"full_attention\", \"full_attention\", "
      "\"full_attention\"], \"query_pre_attn_scalar\": 8");
  LLM_CHECK_EQ(g2_off.model.attn_logit_softcap, 0.0f);
  LLM_CHECK_EQ(g2_off.model.final_logit_softcap, 0.0f);
  LLM_CHECK_EQ(g2_off.model.sliding_window, static_cast<int64_t>(0));
  // Масштаб, равный размерности головы, записывается нулём.
  LLM_CHECK_EQ(g2_off.model.query_pre_attn_scalar, 0.0f);

  // Gemma 3 без полей: основание 1e6 у глобальных слоёв и 1e4 у локальных,
  // «пять скользящих и один полный», пределов нет, нормировка запросов есть.
  const HfConfig g3 = parse("\"model_type\": \"gemma3_text\"");
  LLM_CHECK_EQ(g3.model.rope_theta, 1000000.0f);
  LLM_CHECK_EQ(g3.model.rope_local_theta, 10000.0f);
  LLM_CHECK_EQ(g3.model.sliding_window_period, static_cast<int64_t>(6));
  LLM_CHECK_EQ(g3.model.attn_logit_softcap, 0.0f);
  LLM_CHECK_EQ(g3.model.final_logit_softcap, 0.0f);
  LLM_CHECK(g3.model.qk_norm && g3.model.sandwich_norm);

  // Старое поле sliding_window_pattern и устаревшее имя активации.
  const HfConfig g3_old = parse(
      "\"model_type\": \"gemma3_text\", \"sliding_window_pattern\": 3, "
      "\"hidden_activation\": \"gelu\", \"rope_local_base_freq\": 500.0, "
      "\"rope_theta\": 20000.0");
  LLM_CHECK_EQ(g3_old.model.sliding_window_period, static_cast<int64_t>(3));
  LLM_CHECK_EQ(g3_old.model.rope_local_theta, 500.0f);
  LLM_CHECK_EQ(g3_old.model.rope_theta, 20000.0f);

  // Вложенное описание поворота по типу слоя: растяжение у глобальных, своё
  // основание у локальных.
  const HfConfig nested = parse(
      "\"model_type\": \"gemma3_text\", \"rope_parameters\": "
      "{\"full_attention\": {\"rope_type\": \"linear\", \"factor\": 8.0, "
      "\"rope_theta\": 1000000.0}, \"sliding_attention\": {\"rope_type\": "
      "\"default\", \"rope_theta\": 7000.0}}");
  LLM_CHECK(nested.model.rope_scaling == llm::ops::RopeScaling::kLinear);
  LLM_CHECK_EQ(nested.model.rope_scaling_factor, 8.0f);
  LLM_CHECK_EQ(nested.model.rope_theta, 1000000.0f);
  LLM_CHECK_EQ(nested.model.rope_local_theta, 7000.0f);

  // Без head_dim у Gemma берётся 256 — поле класса, а не деление.
  const HfConfig no_head = llm::serialize::parse_hf_config(
      "{\"vocab_size\": 40, \"hidden_size\": 32, \"num_hidden_layers\": 2, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"rms_norm_eps\": 1e-6, "
      "\"model_type\": \"gemma\"}",
      "ручной", 16);
  LLM_CHECK_EQ(no_head.model.head_dim(), static_cast<int64_t>(256));

  // Первая Gemma: ни окна, ни пределов, ни масштаба внимания.
  const HfConfig g1 = parse("\"model_type\": \"gemma\"");
  LLM_CHECK(!g1.model.sandwich_norm && !g1.model.qk_norm);
  LLM_CHECK_EQ(g1.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(g1.model.attn_logit_softcap, 0.0f);
  LLM_CHECK_EQ(g1.model.query_pre_attn_scalar, 0.0f);
  LLM_CHECK(g1.tie_embeddings);
  // Явное «нет» у связанных эмбеддингов побеждает умолчание.
  LLM_CHECK(!parse("\"model_type\": \"gemma\", \"tie_word_embeddings\": false")
                 .tie_embeddings);
}

LLM_TEST(Hf, GemmaConfigRefusesWhatItCannotExpress) {
  const std::string head =
      "{\"vocab_size\": 40, \"hidden_size\": 32, \"num_hidden_layers\": 6, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"rms_norm_eps\": 1e-6, "
      "\"max_position_embeddings\": 64, \"head_dim\": 8, ";
  const auto refused = [&](const std::string& body,
                           const std::string& fragment) {
    try {
      llm::serialize::parse_hf_config(head + body + "}", "ручной", 16);
    } catch (const std::exception& error) {
      return std::string(error.what()).find(fragment) != std::string::npos;
    }
    return false;
  };
  // Многомодальная Gemma 3: зрительной башни у нас нет.
  LLM_CHECK(refused("\"model_type\": \"gemma3\"", "многомодальной"));
  // Режим энкодера у первой Gemma не существует.
  LLM_CHECK(refused(
      "\"model_type\": \"gemma\", \"use_bidirectional_attention\": true",
      "первой Gemma"));
  // Точный GELU через erf не реализован.
  LLM_CHECK(
      refused("\"model_type\": \"gemma2\", \"hidden_activation\": "
              "\"gelu_new\"",
              "GELU через тангенс"));
  // Схема слоёв, не сводящаяся к периоду.
  LLM_CHECK(refused(
      "\"model_type\": \"gemma2\", \"layer_types\": [\"sliding_attention\", "
      "\"full_attention\", \"full_attention\", \"sliding_attention\", "
      "\"sliding_attention\", \"full_attention\"]",
      "периодом"));
  // Окно у моделей без скользящих слоёв в списке — противоречие.
  LLM_CHECK(refused(
      "\"model_type\": \"gemma2\", \"sliding_window\": null, \"layer_types\": "
      "[\"sliding_attention\", \"full_attention\", \"sliding_attention\", "
      "\"full_attention\", \"sliding_attention\", \"full_attention\"]",
      "окно не задано"));
  // Свободные члены у проекций: у Gemma это общий флаг на четыре.
  LLM_CHECK(refused("\"model_type\": \"gemma\", \"attention_bias\": true",
                    "attention_bias"));
  // Поля Gemma 2 у первой Gemma — чужие.
  LLM_CHECK(refused("\"model_type\": \"gemma\", \"sliding_window\": 8",
                    "смысл которого нам неизвестен"));
}

LLM_TEST(Hf, ForeignLayoutRefusesGemmaCombinationsItCannotWrite) {
  // GeGLU без остальных признаков Gemma, и признаки Gemma без GeGLU, в чужом
  // описании не выражаются, и записывать их молча нельзя.
  llm::nn::ModelConfig no_scale = small_gemma();
  no_scale.scale_embeddings = false;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(no_scale));

  llm::nn::ModelConfig no_centre = small_gemma();
  no_centre.zero_centered_norm = false;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(no_centre));

  // Окно по схеме «первые N полных» у Gemma не выражается.
  llm::nn::ModelConfig first_n = small_gemma2();
  first_n.sliding_window_period = 0;
  first_n.full_attention_layers = 1;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(first_n));

  // Первая Gemma не знает пределов.
  llm::nn::ModelConfig capped_first = small_gemma();
  capped_first.final_logit_softcap = 30.0f;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(capped_first));

  // Локальное основание без нормировки запросов с ключами — не Gemma 3.
  llm::nn::ModelConfig local_in_second = small_gemma2();
  local_in_second.rope_local_theta = 100.0f;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(local_in_second));

  // Растяжение при окне без явного локального основания записало бы другую
  // модель: у Gemma 3 растяжение касается только слоёв без окна.
  llm::nn::ModelConfig stretched = small_gemma3();
  stretched.rope_local_theta = 0.0f;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(stretched));

  // Llama и Qwen не знают GeGLU — но GeGLU и не их раскладка: сочетание
  // с вентилем на выходе внимания у Gemma не бывает.
  llm::nn::ModelConfig gated_gemma = small_gemma();
  gated_gemma.attention_output_gate = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(gated_gemma));

  // Сторож непустоты: сами четыре конфигурации записываются.
  for (const llm::nn::ModelConfig& config : gemma_configs()) {
    LLM_CHECK(!llm::serialize::hf_config_json(config).empty());
  }
}

LLM_TEST(Hf, DenseFirstLayersTravelAsMlpOnlyLayers) {
  // Плотные первые слои у Qwen-MoE — список mlp_only_layers = 0..k-1. Запись,
  // чтение и веса обязаны пройти круг: у плотного слоя имена mlp.gate_proj...,
  // у разреженного — mlp.gate.weight и эксперты, и в одном стеке есть оба вида.
  llm::nn::ModelConfig config = small_qwen3_moe();
  config.n_layers = 3;
  config.moe_first_dense = 2;
  config.validate();
  LLM_CHECK(!config.layer_is_sparse(1) && config.layer_is_sparse(2));

  const std::string json = llm::serialize::hf_config_json(config);
  LLM_CHECK(json.find("\"mlp_only_layers\": [0, 1]") != std::string::npos);
  const HfConfig parsed =
      llm::serialize::parse_hf_config(json, "своё", config.max_seq_len);
  LLM_CHECK(parsed.model == config);

  llm::nn::Model source(config, 4242);
  scatter_parameters(&source, 616);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();
  const std::string path = "/tmp/llm_hf_dense_first.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  llm::nn::Model restored(parsed.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, parsed, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());
  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  float spread = 0.0f;
  for (int64_t i = 1; i < before.numel(); ++i) {
    spread = std::max(spread, std::fabs(before.data()[i] - before.data()[0]));
  }
  LLM_CHECK(spread > 1e-3f);
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK(before.data()[i] == after.data()[i]);
  }

  // Имена: у слоёв 0 и 1 плотный FFN, у слоя 2 разреженный.
  bool dense_zero = false;
  bool sparse_two = false;
  bool wrong = false;
  const std::vector<std::string> names = file.names();
  for (std::size_t i = 0; i < names.size(); ++i) {
    dense_zero =
        dense_zero || names[i] == "model.layers.0.mlp.gate_proj.weight";
    sparse_two = sparse_two || names[i] == "model.layers.2.mlp.gate.weight";
    wrong = wrong || names[i] == "model.layers.0.mlp.gate.weight" ||
            names[i] == "model.layers.2.mlp.gate_proj.weight";
  }
  LLM_CHECK(dense_zero && sparse_two && !wrong);
  std::remove(path.c_str());

  // Qwen3.5-MoE плотных слоёв не знает вовсе.
  llm::nn::ModelConfig hybrid = small_qwen3_moe();
  hybrid.n_layers = 3;
  hybrid.moe_first_dense = 1;
  hybrid.qk_norm = true;
  hybrid.zero_centered_norm = true;
  hybrid.attention_output_gate = true;
  hybrid.moe_shared_hidden = 16;
  hybrid.ffn_hidden = hybrid.moe_hidden;
  hybrid.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(hybrid));
}

LLM_TEST(Hf, RouterFieldsOfDeepSeekAreRefusedByQwenLayouts) {
  // Сигмоидный роутер со сдвигом, группы, множитель и общий эксперт без вентиля
  // в описаниях Qwen негде назвать, и молча их отбросить значило бы записать
  // другую модель.
  const llm::nn::ModelConfig base = small_qwen3_moe();
  LLM_CHECK(!llm::serialize::hf_config_json(base).empty());

  llm::nn::ModelConfig sigmoid = base;
  sigmoid.moe_sigmoid_router = true;
  sigmoid.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(sigmoid));

  llm::nn::ModelConfig grouped = sigmoid;
  grouped.moe_experts = 4;
  grouped.moe_groups = 2;
  grouped.moe_top_groups = 1;
  grouped.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(grouped));

  llm::nn::ModelConfig scaled = base;
  scaled.moe_routed_scale = 2.5f;
  scaled.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(scaled));

  llm::nn::ModelConfig ungated = base;
  ungated.moe_shared_hidden = 16;
  ungated.moe_shared_gate = false;
  ungated.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(ungated));
}

// ---------------------------------------------------------------------------
// Модули MTP у Qwen3.5.

namespace {

llm::nn::ModelConfig small_qwen_mtp(bool moe, int64_t depth = 1) {
  llm::nn::ModelConfig config = moe ? small_qwen35_moe() : small_qwen();
  config.mtp_depth = depth;
  config.mtp_loss_coef = 0.3f;
  config.validate();
  return config;
}

const llm::Tensor* find_parameter_value(llm::nn::Model* model,
                                        const std::string& name) {
  static std::vector<llm::nn::NamedParameter> keep;
  keep = model->parameters();
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (keep[i].name == name) {
      return &keep[i].value->value();
    }
  }
  return nullptr;
}

// Состояние модуля номер depth после его нормировки и логиты: по тому же
// выравниванию, что и в обучении (в позиции i токен i + depth).
std::vector<float> mtp_logits(const llm::nn::Model& model,
                              const std::vector<int32_t>& ids) {
  const int64_t length = static_cast<int64_t>(ids.size());
  llm::autograd::Var previous = model.hidden_states(ids, 1, length);
  std::vector<float> out;
  for (int64_t depth = 1; depth <= model.config().mtp_depth; ++depth) {
    const int64_t cut = length - depth;
    const std::vector<int32_t> shifted(ids.begin() + depth, ids.end());
    previous = model.mtp_hidden(
        depth, llm::autograd::slice(previous, 1, 0, cut), shifted, 1, cut);
    const llm::Tensor logits =
        model.output_logits(previous).value().contiguous();
    out.insert(out.end(), logits.data(), logits.data() + logits.numel());
  }
  return out;
}

}  // namespace

LLM_TEST(Hf, Qwen35MtpSurvivesRoundTripThroughForeignLayout) {
  for (int variant = 0; variant < 2; ++variant) {
    const llm::nn::ModelConfig config = small_qwen_mtp(variant == 1);
    llm::nn::Model source(config, 4242);
    scatter_parameters(&source, 90210 + static_cast<std::uint32_t>(variant));
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
    const llm::autograd::NoGradGuard no_grad;
    const std::vector<float> before = mtp_logits(source, ids);

    const std::string path = "/tmp/llm_hf_qwen_mtp.safetensors";
    llm::serialize::write_safetensors(
        path, llm::serialize::export_hf_weights(&source));
    HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
    // Описание объявляет модуль, но не включает его.
    LLM_CHECK(read.mtp_modules_in_file == 1 && read.model.mtp_depth == 0);
    llm::serialize::request_mtp(&read, 1, 0.3f);
    LLM_CHECK(read.model == config);

    llm::nn::Model restored(read.model, 1);
    const SafeTensors file = SafeTensors::load(path);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(file, read, &restored);
    LLM_CHECK(report.unused.empty());
    LLM_CHECK_EQ(report.values_copied, source.parameter_count());
    const std::vector<float> after = mtp_logits(restored, ids);
    LLM_CHECK(before.size() == after.size() && !before.empty());
    float spread = 0.0f;
    for (std::size_t i = 0; i < before.size(); ++i) {
      LLM_CHECK_MSG(before[i] == after[i], "логит модуля " << i);
      spread = std::max(spread, std::fabs(before[i] - before[0]));
    }
    LLM_CHECK_MSG(spread > 1e-3f, "логиты модуля почти одинаковы");
    std::remove(path.c_str());
  }
}

LLM_TEST(Hf, Qwen35MtpNamesAndFcHalvesAreAsInTheirLoader) {
  // Имена и порядок половин fc — по vLLM (qwen3_5_mtp.py:70-165): mtp.fc
  // (d, 2d) на склейке [эмбеддинг, состояние], mtp.pre_fc_norm_embedding,
  // mtp.pre_fc_norm_hidden, mtp.norm и блок полного внимания под
  // mtp.layers.0. Ожидание выписано вручную.
  const llm::nn::ModelConfig config = small_qwen_mtp(false);
  llm::nn::Model source(config, 4243);
  scatter_parameters(&source, 77);
  std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  std::vector<std::string> mtp;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name.compare(0, 4, "mtp.") == 0) {
      mtp.push_back(exported[i].name);
    }
  }
  const char* const expected[] = {
      "mtp.fc.weight",
      "mtp.pre_fc_norm_embedding.weight",
      "mtp.pre_fc_norm_hidden.weight",
      "mtp.norm.weight",
      "mtp.layers.0.input_layernorm.weight",
      "mtp.layers.0.post_attention_layernorm.weight",
      "mtp.layers.0.self_attn.q_proj.weight",
      "mtp.layers.0.self_attn.k_proj.weight",
      "mtp.layers.0.self_attn.v_proj.weight",
      "mtp.layers.0.self_attn.o_proj.weight",
      "mtp.layers.0.self_attn.q_norm.weight",
      "mtp.layers.0.self_attn.k_norm.weight",
      "mtp.layers.0.mlp.gate_proj.weight",
      "mtp.layers.0.mlp.up_proj.weight",
      "mtp.layers.0.mlp.down_proj.weight",
  };
  LLM_CHECK_EQ(mtp.size(), sizeof(expected) / sizeof(expected[0]));
  for (std::size_t i = 0; i < mtp.size(); ++i) {
    LLM_CHECK_MSG(std::find(mtp.begin(), mtp.end(), expected[i]) != mtp.end(),
                  "нет " << expected[i]);
  }
  // Блок модуля не прячется под номером основного слоя.
  for (std::size_t i = 0; i < exported.size(); ++i) {
    LLM_CHECK(exported[i].name.find("model.layers.4.") == std::string::npos);
  }

  // Порядок половин: fc[o][c] = 1000 * o + c, и первые d столбцов — эмбеддинг.
  const int64_t d = config.d_model;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "mtp.fc.weight") {
      LLM_CHECK(exported[i].value.shape() == llm::Shape({d, 2 * d}));
      for (int64_t o = 0; o < d; ++o) {
        for (int64_t c = 0; c < 2 * d; ++c) {
          exported[i].value.data()[o * 2 * d + c] =
              static_cast<float>(1000 * o + c);
        }
      }
    }
  }
  const std::string path = "/tmp/llm_hf_qwen_mtp_fc.safetensors";
  llm::serialize::write_safetensors(path, exported);
  HfConfig read = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(config), "своё", config.max_seq_len);
  llm::serialize::request_mtp(&read, 1, 0.3f);
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  llm::serialize::import_hf_weights(file, read, &restored);
  const llm::Tensor* from_embedding =
      find_parameter_value(&restored, "mtp1.from_embedding.weight");
  LLM_CHECK(from_embedding != nullptr);
  const llm::Tensor embedding = from_embedding->contiguous();
  const llm::Tensor* from_hidden =
      find_parameter_value(&restored, "mtp1.from_hidden.weight");
  LLM_CHECK(from_hidden != nullptr);
  const llm::Tensor state = from_hidden->contiguous();
  // Наш вес — (вход, выход): элемент (i, o) — это fc[o][i] для эмбеддинга и
  // fc[o][d + i] для состояния.
  for (int64_t i = 0; i < d; ++i) {
    for (int64_t o = 0; o < d; ++o) {
      LLM_CHECK(embedding.data()[i * d + o] ==
                static_cast<float>(1000 * o + i));
      LLM_CHECK(state.data()[i * d + o] ==
                static_cast<float>(1000 * o + d + i));
    }
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, Qwen35MtpWithSeveralLayersSharesFcAndNorms) {
  // У vLLM один fc, три нормировки и несколько блоков под mtp.layers.<n>; у нас
  // у каждого модуля свой набор, и общий читается в каждый. Файл на два модуля
  // собирается из записанного одного: второй блок — копия первого со сдвигом.
  const llm::nn::ModelConfig one = small_qwen_mtp(false, 1);
  llm::nn::Model source(one, 4244);
  scatter_parameters(&source, 78);
  std::vector<NamedTensor> tensors = llm::serialize::export_hf_weights(&source);
  const std::size_t original = tensors.size();
  for (std::size_t i = 0; i < original; ++i) {
    const std::string from = "mtp.layers.0.";
    if (tensors[i].name.compare(0, from.size(), from) == 0) {
      NamedTensor copy = tensors[i];
      copy.name = "mtp.layers.1." + tensors[i].name.substr(from.size());
      copy.value = copy.value.contiguous();
      llm::Tensor shifted = llm::Tensor::uninitialized(copy.value.shape());
      for (int64_t k = 0; k < shifted.numel(); ++k) {
        shifted.data()[k] = copy.value.data()[k] + 0.125f;
      }
      copy.value = shifted;
      tensors.push_back(copy);
    }
  }
  const std::string path = "/tmp/llm_hf_qwen_mtp_two.safetensors";
  llm::serialize::write_safetensors(path, tensors);
  std::string text = llm::serialize::hf_config_json(one);
  const std::string field = "\"mtp_num_hidden_layers\": 1";
  const std::size_t at = text.find(field);
  LLM_CHECK(at != std::string::npos);
  text.replace(at, field.size(), "\"mtp_num_hidden_layers\": 2");
  HfConfig read = llm::serialize::parse_hf_config(text, "два", 8);
  LLM_CHECK(read.mtp_modules_in_file == 2);
  llm::serialize::request_mtp(&read, 2, 0.3f);
  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, restored.parameter_count());

  const char* const shared[] = {"from_embedding.weight", "from_hidden.weight",
                                "embed_norm.weight", "hidden_norm.weight",
                                "out_norm.weight"};
  for (std::size_t i = 0; i < sizeof(shared) / sizeof(shared[0]); ++i) {
    const llm::Tensor a =
        find_parameter_value(&restored, std::string("mtp1.") + shared[i])
            ->contiguous();
    const llm::Tensor b =
        find_parameter_value(&restored, std::string("mtp2.") + shared[i])
            ->contiguous();
    for (int64_t k = 0; k < a.numel(); ++k) {
      LLM_CHECK_MSG(a.data()[k] == b.data()[k], shared[i] << " " << k);
    }
  }
  // Блоки разные: у второго все числа сдвинуты на 0.125 (нормировка слоя —
  // вектор, он переносится как есть).
  const llm::Tensor n1 =
      find_parameter_value(&restored, "mtp1.block.mlp_norm.weight")
          ->contiguous();
  const llm::Tensor n2 =
      find_parameter_value(&restored, "mtp2.block.mlp_norm.weight")
          ->contiguous();
  for (int64_t k = 0; k < n1.numel(); ++k) {
    LLM_CHECK(n2.data()[k] == n1.data()[k] + 0.125f);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, Qwen35MtpRefusalsAreSpecific) {
  const llm::nn::ModelConfig config = small_qwen_mtp(false);
  const std::string text = llm::serialize::hf_config_json(config);
  HfConfig read = llm::serialize::parse_hf_config(text, "x", 8);
  LLM_CHECK(read.mtp_modules_in_file == 1);
  // Больше модулей, чем объявлено; ноль; вес потери не положителен.
  HfConfig too_deep = read;
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&too_deep, 2, 0.3f));
  // Поле опущено — один модуль, как у vLLM; отрицательное — отказ.
  std::string without = text;
  const std::string field = "  \"mtp_num_hidden_layers\": 1,\n";
  const std::size_t at = without.find(field);
  LLM_CHECK(at != std::string::npos);
  without.erase(at, field.size());
  LLM_CHECK(
      llm::serialize::parse_hf_config(without, "x", 8).mtp_modules_in_file ==
      1);
  std::string negative = text;
  negative.replace(negative.find("\"mtp_num_hidden_layers\": 1"),
                   std::string("\"mtp_num_hidden_layers\": 1").size(),
                   "\"mtp_num_hidden_layers\": -1");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(negative, "x", 8));

  // У Qwen3 поля нет, и оно отвергается как незнакомое.
  std::string qwen3 = llm::serialize::hf_config_json(small_qwen3());
  qwen3.replace(qwen3.find("\"model_type\""), 0,
                "\"mtp_num_hidden_layers\": 1,\n  ");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(qwen3, "q3", 8));

  // Запись: несколько модулей и чужие раскладки не выражаются.
  llm::nn::ModelConfig two = small_qwen_mtp(false, 2);
  llm::nn::Model many(two, 1);
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&many));
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(two));
  llm::nn::ModelConfig plain = small_qwen3();
  plain.mtp_depth = 1;
  plain.mtp_loss_coef = 0.3f;
  plain.validate();
  llm::nn::Model qwen3_model(plain, 1);
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&qwen3_model));
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(plain));

  // Модель с модулем, файл без него.
  llm::nn::Model without_module(small_qwen(), 4245);
  const std::string path = "/tmp/llm_hf_qwen_mtp_missing.safetensors";
  llm::serialize::write_safetensors(
      path, llm::serialize::export_hf_weights(&without_module));
  HfConfig wanted = llm::serialize::parse_hf_config(
      llm::serialize::hf_config_json(small_qwen()), "x", 8);
  LLM_CHECK(wanted.mtp_modules_in_file == 1);
  llm::serialize::request_mtp(&wanted, 1, 0.3f);
  llm::nn::Model target(wanted.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, wanted, &target));
  std::remove(path.c_str());
}

LLM_TEST(Hf, VaultGemmaIsGemma2WithoutPostNormsAndReadsItsOwnNames) {
  // modeling_vaultgemma.py (прочитан): блок Gemma 2, у которого нет
  // post_attention_layernorm и post_feedforward_layernorm; остаются
  // input_layernorm и pre_feedforward_layernorm. Config — тот же класс
  // (configuration_vaultgemma.py отличается от gemma2 только отсутствием
  // use_bidirectional_attention), поэтому умолчания Gemma 2.
  const std::string json =
      "{\"model_type\": \"vaultgemma\", \"vocab_size\": 40, "
      "\"hidden_size\": 32, \"num_hidden_layers\": 4, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"head_dim\": 8, \"rms_norm_eps\": 1e-6, "
      "\"max_position_embeddings\": 64, \"sliding_window\": 3, "
      "\"query_pre_attn_scalar\": 7, \"attn_logit_softcapping\": 40.0, "
      "\"final_logit_softcapping\": 25.0}";
  const HfConfig read = llm::serialize::parse_hf_config(json, "vault", 16);
  const llm::nn::ModelConfig& m = read.model;
  LLM_CHECK(!m.sandwich_norm && m.scale_embeddings && m.zero_centered_norm &&
            !m.qk_norm);
  LLM_CHECK(m.ffn == llm::nn::FfnKind::kGeGlu);
  LLM_CHECK_EQ(m.attn_logit_softcap, 40.0f);
  LLM_CHECK_EQ(m.final_logit_softcap, 25.0f);
  LLM_CHECK_EQ(m.sliding_window, static_cast<int64_t>(3));
  LLM_CHECK_EQ(m.sliding_window_period, static_cast<int64_t>(2));
  LLM_CHECK_EQ(m.query_pre_attn_scalar, 7.0f);
  // Без полей — умолчания Gemma 2: пределы 50 и 30, окно 4096.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\": \"vaultgemma\", \"vocab_size\": 40, "
      "\"hidden_size\": 32, \"num_hidden_layers\": 4, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"head_dim\": 8, \"rms_norm_eps\": 1e-6, "
      "\"max_position_embeddings\": 64}",
      "vault", 16);
  LLM_CHECK(!bare.model.sandwich_norm);
  LLM_CHECK_EQ(bare.model.attn_logit_softcap, 50.0f);
  LLM_CHECK_EQ(bare.model.final_logit_softcap, 30.0f);
  LLM_CHECK(bare.tie_embeddings);

  // Файл. Значения берутся из модели Gemma 2 с теми же весами, а имена
  // выкидываются так, как они выкинуты у VaultGemma: две нормировки после
  // подслоёв отсутствуют, а pre_feedforward_layernorm — нормировка перед FFN.
  llm::nn::ModelConfig twin_config = m;
  twin_config.sandwich_norm = true;
  twin_config.validate();
  llm::nn::Model vault(m, 91);
  scatter_parameters(&vault, 55);
  llm::nn::Model twin(twin_config, 92);
  {
    std::vector<llm::nn::NamedParameter> from = vault.parameters();
    std::vector<llm::nn::NamedParameter> to = twin.parameters();
    for (std::size_t i = 0; i < to.size(); ++i) {
      bool found = false;
      for (std::size_t k = 0; k < from.size(); ++k) {
        if (from[k].name == to[i].name) {
          to[i].value->value() = from[k].value->value().contiguous();
          found = true;
        }
      }
      LLM_CHECK_MSG(found || to[i].name.find("_post_norm") != std::string::npos,
                    to[i].name);
    }
  }
  std::vector<NamedTensor> file;
  const std::vector<NamedTensor> all = llm::serialize::export_hf_weights(&twin);
  for (std::size_t i = 0; i < all.size(); ++i) {
    const std::string& name = all[i].name;
    if (name.find("post_attention_layernorm") != std::string::npos ||
        name.find("post_feedforward_layernorm") != std::string::npos) {
      continue;
    }
    file.push_back(all[i]);
  }
  const std::string path = "/tmp/llm_vaultgemma.safetensors";
  llm::serialize::write_safetensors(path, file);
  llm::nn::Model restored(m, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(SafeTensors::load(path), read,
                                        &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, vault.parameter_count());
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor want = vault.forward(ids, 2, 3).value().contiguous();
  const llm::Tensor got = restored.forward(ids, 2, 3).value().contiguous();
  float spread = 0.0f;
  for (int64_t i = 1; i < want.numel(); ++i)
    spread = std::max(spread, std::fabs(want.data()[i] - want.data()[0]));
  LLM_CHECK_GT(spread, 1e-3f);
  for (int64_t i = 0; i < want.numel(); ++i)
    LLM_CHECK_MSG(want.data()[i] == got.data()[i], "логит " << i);
  // Страж: если бы нормировка перед FFN читалась под именем Gemma 1
  // (post_attention_layernorm), файл без него не прочитался бы вовсе — а у
  // Gemma 1 модель с этими же полями отвергается.
  std::vector<NamedTensor> without;
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name.find("pre_feedforward_layernorm") == std::string::npos)
      without.push_back(file[i]);
  llm::serialize::write_safetensors(path, without);
  llm::nn::Model other(m, 2);
  LLM_EXPECT_THROWS(
      llm::serialize::import_hf_weights(SafeTensors::load(path), read, &other));
  // Записать VaultGemma мы не пишем: отказ, а не молчаливые имена Gemma 1.
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&vault));
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(m));
  std::remove(path.c_str());
}

LLM_TEST(Hf, VaultGemmaIsRecognisedByAnyOneOfTheGemma2Features) {
  // Любой из признаков Gemma 2 без сэндвича — это VaultGemma, а не первая
  // Gemma: пределы логитов, окно, масштаб внимания. По одному, чтобы
  // потерянное условие не пряталось за соседним.
  const auto variant = [&](int which) {
    llm::nn::ModelConfig m = small_gemma();
    if (which == 0) m.attn_logit_softcap = 40.0f;
    if (which == 1) m.final_logit_softcap = 25.0f;
    if (which == 2) {
      m.sliding_window = 3;
      m.sliding_window_period = 2;
    }
    if (which == 3) m.query_pre_attn_scalar = 7.0f;
    m.validate();
    return m;
  };
  for (int which = 0; which < 4; ++which) {
    const llm::nn::ModelConfig m = variant(which);
    llm::nn::ModelConfig twin_config = m;
    twin_config.sandwich_norm = true;
    twin_config.validate();
    llm::nn::Model vault(m, 91 + which);
    scatter_parameters(&vault, 55 + which);
    llm::nn::Model twin(twin_config, 92);
    std::vector<llm::nn::NamedParameter> from = vault.parameters();
    std::vector<llm::nn::NamedParameter> to = twin.parameters();
    for (std::size_t i = 0; i < to.size(); ++i)
      for (std::size_t k = 0; k < from.size(); ++k)
        if (from[k].name == to[i].name)
          to[i].value->value() = from[k].value->value().contiguous();
    std::vector<NamedTensor> file;
    for (const NamedTensor& t : llm::serialize::export_hf_weights(&twin)) {
      if (t.name.find("post_attention_layernorm") == std::string::npos &&
          t.name.find("post_feedforward_layernorm") == std::string::npos) {
        file.push_back(t);
      }
    }
    const std::string path = "/tmp/llm_vaultgemma_one.safetensors";
    llm::serialize::write_safetensors(path, file);
    HfConfig read;
    read.model = m;
    read.tie_embeddings = true;
    llm::nn::Model restored(m, 1);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(SafeTensors::load(path), read,
                                          &restored);
    LLM_CHECK_MSG(report.unused.empty(), "признак " << which);
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
    const llm::Tensor want = vault.forward(ids, 2, 3).value().contiguous();
    const llm::Tensor got = restored.forward(ids, 2, 3).value().contiguous();
    for (int64_t i = 0; i < want.numel(); ++i)
      LLM_CHECK_MSG(want.data()[i] == got.data()[i],
                    "признак " << which << ", логит " << i);
    std::remove(path.c_str());
  }
}
