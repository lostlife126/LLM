// Чтение чужих моделей: config.json, раскладка весов, соглашения.
//
// Главное здесь — не то, что файл читается, а то, что читается правильно.
// Расхождения между нашей реализацией и transformers таковы, что неправильно
// прочитанная модель работает и выдаёт связный текст, просто не тот. Поэтому
// каждое соглашение проверяется отдельно, а не только сквозным прогоном.

#include <cmath>
#include <cstdio>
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

llm::nn::ModelConfig small_qwen3() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.rope_theta = 1000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = llm::nn::NormKind::kRmsNorm;
  config.ffn = llm::nn::FfnKind::kSwiGlu;
  config.qk_norm = true;
  // d_model / n_heads = 6, а у Qwen3 head_dim задаётся отдельно (8).
  config.head_dim_override = 8;
  config.tie_embeddings = true;
  config.validate();
  return config;
}

llm::nn::ModelConfig small_qwen2() {
  llm::nn::ModelConfig config;
  config.vocab_size = 37;
  config.d_model = 24;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 40;
  config.rope_theta = 1000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = llm::nn::NormKind::kRmsNorm;
  config.ffn = llm::nn::FfnKind::kSwiGlu;
  config.qk_norm = false;
  config.attention_bias = true;
  config.tie_embeddings = true;
  config.validate();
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
      llm::serialize::halves_to_pairs(input, heads, head_dim);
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
      llm::serialize::pairs_to_halves(ours, heads, head_dim);
  for (int64_t row = 0; row < heads * head_dim; ++row) {
    LLM_EXPECT_NEAR(back(row, 0), static_cast<double>(row), 0.0);
  }
}

LLM_TEST(Hf, Qwen35ValueHeadsMoveBetweenGroupedAndTiledOrder) {
  // Две головы ключей и по три головы значений на каждую: в transformers
  // головы значений лежат сгруппированно [k0v0 k0v1 k0v2 k1v0 k1v1 k1v2] (номера
  // 0..5), в GGUF после конвертера llama.cpp — плиточно
  // [k0v0 k1v0 k0v1 k1v1 k0v2 k1v2], то есть 0 3 1 4 2 5.
  const int64_t key_heads = 2;
  const int64_t per_key = 3;
  const int64_t tiled_order[6] = {0, 3, 1, 4, 2, 5};

  // Вектор, по одному числу на голову.
  std::vector<float> values;
  for (int64_t head = 0; head < 6; ++head) {
    values.push_back(static_cast<float>(head));
  }
  const llm::Tensor vector =
      llm::Tensor::from_values(llm::Shape({6}), values);
  const llm::Tensor tiled = llm::serialize::qwen35_permute_value_heads(
      vector, 0, 0, key_heads, per_key, 1, true);
  for (int64_t head = 0; head < 6; ++head) {
    LLM_EXPECT_NEAR(tiled(head), static_cast<double>(tiled_order[head]), 0.0);
  }
  const llm::Tensor grouped = llm::serialize::qwen35_permute_value_heads(
      tiled, 0, 0, key_heads, per_key, 1, false);
  for (int64_t head = 0; head < 6; ++head) {
    LLM_EXPECT_NEAR(grouped(head), static_cast<double>(head), 0.0);
  }

  // Матрица, строки по две на голову, с общим началом из двух строк (q/k у
  // attn_qkv): значения 10 * строка + столбец; переставляются только строки с
  // номера 2, а первые две остаются на месте.
  std::vector<float> matrix;
  for (int64_t row = 0; row < 2 + 12; ++row) {
    for (int64_t column = 0; column < 2; ++column) {
      matrix.push_back(static_cast<float>(10 * row + column));
    }
  }
  const llm::Tensor rows =
      llm::Tensor::from_values(llm::Shape({14, 2}), matrix);
  const llm::Tensor moved = llm::serialize::qwen35_permute_value_heads(
      rows, 0, 2, key_heads, per_key, 2, true);
  for (int64_t row = 0; row < 2; ++row) {
    LLM_EXPECT_NEAR(moved(row, 0), 10.0 * row, 0.0);
  }
  for (int64_t head = 0; head < 6; ++head) {
    for (int64_t item = 0; item < 2; ++item) {
      // В плиточной голове head лежит сгруппированная tiled_order[head].
      const int64_t source_row = 2 + tiled_order[head] * 2 + item;
      LLM_EXPECT_NEAR(moved(2 + head * 2 + item, 1), 10.0 * source_row + 1,
                      0.0);
    }
  }

  // Столбцы (входная ось ssm_out): та же перестановка по второй оси.
  const llm::Tensor columns_in =
      llm::Tensor::from_values(llm::Shape({2, 6}),
                               std::vector<float>{0, 1, 2, 3, 4, 5, 10, 11,
                                                  12, 13, 14, 15});
  const llm::Tensor columns_out = llm::serialize::qwen35_permute_value_heads(
      columns_in, 1, 0, key_heads, per_key, 1, true);
  for (int64_t head = 0; head < 6; ++head) {
    LLM_EXPECT_NEAR(columns_out(0, head),
                    static_cast<double>(tiled_order[head]), 0.0);
    LLM_EXPECT_NEAR(columns_out(1, head),
                    10.0 + static_cast<double>(tiled_order[head]), 0.0);
  }

  // Отказы: не умещается в ось, ранг три.
  LLM_EXPECT_THROWS(llm::serialize::qwen35_permute_value_heads(
      vector, 0, 1, key_heads, per_key, 1, true));
  LLM_EXPECT_THROWS(llm::serialize::qwen35_permute_value_heads(
      llm::Tensor::zeros(llm::Shape({2, 2, 2})), 0, 0, 1, 1, 1, true));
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
  const HfConfig with_mlp_bias = llm::serialize::parse_hf_config(
      with(",\"mlp_bias\":true"), "проба", 8);
  LLM_CHECK(with_mlp_bias.model.mlp_bias);

  // Другая активация — другой FFN.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"hidden_act\":\"gelu\""), "п", 8));

  // Линейное растяжение позиций поддержано; незнакомый вид — отказ.
  const HfConfig linear = llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}"), "проба",
      8);
  LLM_CHECK(linear.model.rope_scaling ==
            llm::nn::ModelConfig::RopeScalingKind::kLinear);
  LLM_EXPECT_NEAR(linear.model.rope_scaling_factor, 2.0, 1e-6);
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"type\":\"dynamic\",\"factor\":2.0}"), "п", 8));

  // Модель уже в нашей раскладке каналов — перестановка её испортит.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_interleaved\":true"), "п", 8));

  // Незнакомое поле: оно может менять вычисление, и пропустить его нельзя.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"sliding_window\":4096"), "п", 8));

  // Незнакомая архитектура.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"mistral\",\"vocab_size\":32,\"hidden_size\":8,"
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

LLM_TEST(Hf, ReadsGemmaConfigs) {
  const char* const gemma1 = R"({
    "architectures": ["GemmaForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "head_dim": 256,
    "hidden_act": "gelu",
    "hidden_activation": null,
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 16384,
    "max_position_embeddings": 8192,
    "model_type": "gemma",
    "num_attention_heads": 8,
    "num_hidden_layers": 18,
    "num_key_value_heads": 1,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-06,
    "rope_scaling": null,
    "rope_theta": 10000.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.44.2",
    "use_cache": true,
    "vocab_size": 256000
  })";
  const char* const gemma2 = R"({
    "architectures": ["Gemma2ForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "attn_logit_softcapping": 50.0,
    "bos_token_id": 2,
    "cache_implementation": "hybrid",
    "eos_token_id": 1,
    "final_logit_softcapping": 30.0,
    "head_dim": 256,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 2304,
    "intermediate_size": 9216,
    "max_position_embeddings": 8192,
    "model_type": "gemma2",
    "num_attention_heads": 8,
    "num_hidden_layers": 26,
    "num_key_value_heads": 4,
    "pad_token_id": 0,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "torch_dtype": "bfloat16",
    "use_cache": true,
    "vocab_size": 256000
  })";
  const char* const gemma3 = R"({
    "_sliding_window_pattern": 6,
    "architectures": ["Gemma3ForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "attn_logit_softcapping": null,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "final_logit_softcapping": null,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 640,
    "intermediate_size": 2048,
    "layer_types": [
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention"
    ],
    "max_position_embeddings": 32768,
    "model_type": "gemma3_text",
    "num_attention_heads": 4,
    "num_hidden_layers": 18,
    "num_key_value_heads": 1,
    "pad_token_id": 0,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-06,
    "rope_local_base_freq": 10000.0,
    "rope_scaling": null,
    "rope_theta": 1000000.0,
    "sliding_window": 512,
    "torch_dtype": "bfloat16",
    "use_bidirectional_attention": false,
    "use_cache": true,
    "vocab_size": 262144
  })";

  const HfConfig c1 = llm::serialize::parse_hf_config(gemma1, "gemma1", 64);
  LLM_CHECK(c1.model.norm == llm::nn::NormKind::kGemmaRmsNorm);
  LLM_CHECK(c1.model.ffn == llm::nn::FfnKind::kGeGlu);
  LLM_CHECK(c1.model.scale_embeddings);
  LLM_CHECK(!c1.model.sandwich_norm);
  LLM_CHECK(!c1.model.qk_norm);
  LLM_CHECK_EQ(c1.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK_EQ(c1.model.n_layers, static_cast<int64_t>(18));
  LLM_CHECK_EQ(c1.model.n_kv_heads, static_cast<int64_t>(1));
  LLM_CHECK(c1.tie_embeddings);
  LLM_CHECK_EQ(c1.eos_token_id, static_cast<int64_t>(1));
  LLM_CHECK_EQ(c1.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(c1.model.attn_logit_softcapping, 0.0f);

  const HfConfig c2 = llm::serialize::parse_hf_config(gemma2, "gemma2", 64);
  LLM_CHECK(c2.model.sandwich_norm);
  LLM_CHECK(!c2.model.qk_norm);
  LLM_CHECK_EQ(c2.model.head_dim(), static_cast<int64_t>(256));
  LLM_EXPECT_NEAR(c2.model.attn_logit_softcapping, 50.0, 1e-6);
  LLM_EXPECT_NEAR(c2.model.final_logit_softcapping, 30.0, 1e-6);
  LLM_CHECK_EQ(c2.model.sliding_window, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(c2.model.sliding_window_pattern, static_cast<int64_t>(2));
  LLM_EXPECT_NEAR(c2.model.attn_scale_scalar, 256.0, 1e-6);

  const HfConfig c3 = llm::serialize::parse_hf_config(gemma3, "gemma3", 64);
  LLM_CHECK(c3.model.sandwich_norm);
  LLM_CHECK(c3.model.qk_norm);
  LLM_CHECK_EQ(c3.model.d_model, static_cast<int64_t>(640));
  LLM_CHECK_EQ(c3.model.n_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(c3.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK_EQ(c3.model.head_dim_override, static_cast<int64_t>(256));
  LLM_CHECK_EQ(c3.model.sliding_window, static_cast<int64_t>(512));
  LLM_CHECK_EQ(c3.model.sliding_window_pattern, static_cast<int64_t>(6));
  LLM_EXPECT_NEAR(c3.model.rope_theta, 1000000.0, 1e-3);
  LLM_EXPECT_NEAR(c3.model.rope_local_theta, 10000.0, 1e-3);
  LLM_EXPECT_NEAR(c3.model.attn_logit_softcapping, 0.0, 1e-6);
  LLM_CHECK(c3.model.layer_is_sliding(0));
  LLM_CHECK(!c3.model.layer_is_sliding(5));
}

LLM_TEST(Hf, GemmaRoundTripThroughForeignLayout) {
  const auto small_gemma = [](int kind) {
    llm::nn::ModelConfig config;
    config.vocab_size = 32;
    config.d_model = 16;
    config.n_layers = 2;
    config.n_heads = 4;
    config.n_kv_heads = 2;
    config.max_seq_len = 8;
    config.ffn_hidden = 24;
    config.norm = llm::nn::NormKind::kGemmaRmsNorm;
    config.ffn = llm::nn::FfnKind::kGeGlu;
    config.scale_embeddings = true;
    if (kind >= 1) {
      config.sandwich_norm = true;
      config.attn_scale_scalar = 4.0f;
      config.sliding_window = 4;
      config.sliding_window_pattern = 2;
    }
    if (kind == 1) {
      config.attn_logit_softcapping = 50.0f;
      config.final_logit_softcapping = 30.0f;
    }
    if (kind == 2) {
      config.qk_norm = true;
      config.head_dim_override = 8;
      config.rope_theta = 1000000.0f;
      config.rope_local_theta = 10000.0f;
    }
    config.validate();
    return config;
  };

  for (int kind = 0; kind < 3; ++kind) {
    const llm::nn::ModelConfig config = small_gemma(kind);
    llm::nn::Model source(config, 500 + kind);
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
    const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

    const std::string path =
        "llm_gemma_roundtrip_" + std::to_string(kind) + ".safetensors";
    const std::vector<NamedTensor> exported =
        llm::serialize::export_hf_weights(&source);
    llm::serialize::write_safetensors(path, exported);

    const std::string json = llm::serialize::hf_config_json(config);
    const HfConfig read = llm::serialize::parse_hf_config(
        json, "gemma", config.max_seq_len);
    LLM_CHECK_MSG(read.model == config,
                  "config.json не сошёлся для gemma kind " << kind << ":\n"
                                                           << read.model.to_string());
    llm::nn::Model restored(read.model, 1);
    const SafeTensors file = SafeTensors::load(path);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(file, read, &restored);
    LLM_CHECK(report.unused.empty());
    LLM_CHECK_EQ(report.values_copied, source.parameter_count());

    const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
    for (int64_t i = 0; i < before.numel(); ++i) {
      LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                    "gemma kind " << kind << ", логит " << i << " разошёлся: "
                                  << before.data()[i] << " против "
                                  << after.data()[i]);
    }
    std::remove(path.c_str());
  }
}

LLM_TEST(Hf, ReadsQwen3Config) {
  const char* const qwen3 = R"({
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "max_position_embeddings": 40960,
    "max_window_layers": 28,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": null,
    "rope_theta": 1000000,
    "sliding_window": null,
    "tie_word_embeddings": true,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.51.0",
    "use_cache": true,
    "use_sliding_window": false,
    "vocab_size": 151936
  })";
  const HfConfig c = llm::serialize::parse_hf_config(qwen3, "qwen3", 128);
  LLM_CHECK(c.model.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(c.model.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(c.model.position == llm::nn::PositionKind::kRope);
  LLM_CHECK(c.model.qk_norm);
  LLM_CHECK(!c.model.scale_embeddings);
  LLM_CHECK(!c.model.sandwich_norm);
  LLM_CHECK_EQ(c.model.vocab_size, static_cast<int64_t>(151936));
  LLM_CHECK_EQ(c.model.d_model, static_cast<int64_t>(1024));
  LLM_CHECK_EQ(c.model.n_layers, static_cast<int64_t>(28));
  LLM_CHECK_EQ(c.model.n_heads, static_cast<int64_t>(16));
  LLM_CHECK_EQ(c.model.n_kv_heads, static_cast<int64_t>(8));
  LLM_CHECK_EQ(c.model.ffn_hidden, static_cast<int64_t>(3072));
  LLM_CHECK_EQ(c.model.head_dim(), static_cast<int64_t>(128));
  LLM_CHECK_EQ(c.model.head_dim_override, static_cast<int64_t>(128));
  LLM_EXPECT_NEAR(c.model.norm_eps, 1e-6, 1e-12);
  LLM_EXPECT_NEAR(c.model.rope_theta, 1000000.0, 1e-3);
  LLM_CHECK(c.tie_embeddings);
  LLM_CHECK_EQ(c.eos_token_id, static_cast<int64_t>(151645));
  LLM_CHECK_EQ(c.architecture, std::string("Qwen3ForCausalLM"));
  LLM_CHECK_EQ(c.model_type, std::string("qwen3"));
  LLM_CHECK_EQ(c.model.max_seq_len, static_cast<int64_t>(128));
  LLM_CHECK_EQ(c.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(c.model.attn_scale_scalar, 0.0f);
}

LLM_TEST(Hf, Qwen3RejectsUnsupported) {
  const auto with = [](const std::string& extra) {
    return std::string(
               "{\"model_type\":\"qwen3\",\"vocab_size\":32,"
               "\"hidden_size\":8,\"num_hidden_layers\":1,"
               "\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"intermediate_size\":16,\"rms_norm_eps\":1e-5,"
               "\"head_dim\":4") +
           extra + "}";
  };
  const HfConfig ok = llm::serialize::parse_hf_config(with(""), "qwen3", 8);
  LLM_CHECK(ok.model.qk_norm);
  LLM_CHECK_EQ(ok.model.head_dim(), static_cast<int64_t>(4));

  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with(",\"attention_bias\":true"), "п", 8));
  const HfConfig with_mlp_bias = llm::serialize::parse_hf_config(
      with(",\"mlp_bias\":true"), "qwen3", 8);
  LLM_CHECK(with_mlp_bias.model.mlp_bias);
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0}"), "п",
      8));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"use_sliding_window\":true"), "п", 8));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"sliding_window\":4096"), "п", 8));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"hidden_act\":\"gelu\""), "п", 8));
  // MoE-поля не входят в белый список: отказ, а не тихая загрузка dense-части.
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with(",\"num_experts\":4"), "п", 8));
}

LLM_TEST(Hf, Qwen3RoundTripThroughForeignLayout) {
  const llm::nn::ModelConfig config = small_qwen3();
  llm::nn::Model source(config, 777);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "llm_qwen3_roundtrip.safetensors";
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  bool saw_q_norm = false;
  bool saw_k_norm = false;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "model.layers.0.self_attn.q_norm.weight") {
      saw_q_norm = true;
    }
    if (exported[i].name == "model.layers.0.self_attn.k_norm.weight") {
      saw_k_norm = true;
    }
  }
  LLM_CHECK(saw_q_norm);
  LLM_CHECK(saw_k_norm);
  llm::serialize::write_safetensors(path, exported);

  const std::string json = llm::serialize::hf_config_json(config);
  const HfConfig read = llm::serialize::parse_hf_config(json, "qwen3",
                                                       config.max_seq_len);
  LLM_CHECK_EQ(read.model_type, std::string("qwen3"));
  LLM_CHECK_MSG(read.model == config,
                "config.json Qwen3 не сошёлся:\n" << read.model.to_string());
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
                  "Qwen3, логит " << i << " разошёлся: " << before.data()[i]
                                  << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, ReadsQwen2Config) {
  const char* const qwen2 = R"({
    "architectures": ["Qwen2ForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "hidden_act": "silu",
    "hidden_size": 896,
    "initializer_range": 0.02,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "max_window_layers": 21,
    "model_type": "qwen2",
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "sliding_window": 32768,
    "tie_word_embeddings": true,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.43.1",
    "use_cache": true,
    "use_sliding_window": false,
    "vocab_size": 151936
  })";
  const HfConfig c = llm::serialize::parse_hf_config(qwen2, "qwen2", 128);
  LLM_CHECK(c.model.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(c.model.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(c.model.position == llm::nn::PositionKind::kRope);
  LLM_CHECK(!c.model.qk_norm);
  LLM_CHECK(c.model.attention_bias);
  LLM_CHECK(!c.model.scale_embeddings);
  LLM_CHECK(!c.model.sandwich_norm);
  LLM_CHECK_EQ(c.model.vocab_size, static_cast<int64_t>(151936));
  LLM_CHECK_EQ(c.model.d_model, static_cast<int64_t>(896));
  LLM_CHECK_EQ(c.model.n_layers, static_cast<int64_t>(24));
  LLM_CHECK_EQ(c.model.n_heads, static_cast<int64_t>(14));
  LLM_CHECK_EQ(c.model.n_kv_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(c.model.ffn_hidden, static_cast<int64_t>(4864));
  LLM_CHECK_EQ(c.model.head_dim(), static_cast<int64_t>(64));
  LLM_CHECK_EQ(c.model.head_dim_override, static_cast<int64_t>(0));
  LLM_EXPECT_NEAR(c.model.norm_eps, 1e-6, 1e-12);
  LLM_EXPECT_NEAR(c.model.rope_theta, 1000000.0, 1e-3);
  LLM_CHECK(c.tie_embeddings);
  LLM_CHECK_EQ(c.eos_token_id, static_cast<int64_t>(151645));
  LLM_CHECK_EQ(c.architecture, std::string("Qwen2ForCausalLM"));
  LLM_CHECK_EQ(c.model_type, std::string("qwen2"));
  LLM_CHECK_EQ(c.model.max_seq_len, static_cast<int64_t>(128));
  // sliding_window=32768 при use_sliding_window=false не включает окно.
  LLM_CHECK_EQ(c.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(c.model.attn_scale_scalar, 0.0f);
}

LLM_TEST(Hf, Qwen2RejectsUnsupported) {
  const auto with = [](const std::string& extra) {
    return std::string(
               "{\"model_type\":\"qwen2\",\"vocab_size\":32,"
               "\"hidden_size\":8,\"num_hidden_layers\":1,"
               "\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"intermediate_size\":16,\"rms_norm_eps\":1e-5") +
           extra + "}";
  };
  const HfConfig ok = llm::serialize::parse_hf_config(with(""), "qwen2", 8);
  LLM_CHECK(ok.model.attention_bias);
  LLM_CHECK(!ok.model.qk_norm);
  LLM_CHECK_EQ(ok.model.head_dim(), static_cast<int64_t>(4));
  const HfConfig ignored = llm::serialize::parse_hf_config(
      with(",\"use_sliding_window\":false,\"sliding_window\":32768"), "qwen2",
      8);
  LLM_CHECK_EQ(ignored.model.sliding_window, static_cast<int64_t>(0));

  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"attention_bias\":false"), "п", 8));
  const HfConfig with_mlp_bias = llm::serialize::parse_hf_config(
      with(",\"mlp_bias\":true"), "qwen2", 8);
  LLM_CHECK(with_mlp_bias.model.mlp_bias);
  // Yarn без original_max_position_embeddings — отказ; полный набор — ок.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0}"), "п",
      8));
  const HfConfig yarn = llm::serialize::parse_hf_config(
      with(",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
           "\"original_max_position_embeddings\":32768}"),
      "qwen2", 8);
  LLM_CHECK(yarn.model.rope_scaling ==
            llm::nn::ModelConfig::RopeScalingKind::kYarn);
  LLM_CHECK_EQ(yarn.model.rope_scaling_original_max,
               static_cast<int64_t>(32768));
  LLM_EXPECT_NEAR(yarn.model.rope_beta_fast, 32.0, 1e-6);
  LLM_EXPECT_NEAR(yarn.model.rope_beta_slow, 1.0, 1e-6);
  LLM_EXPECT_NEAR(yarn.model.rope_attention_factor,
                  0.1 * std::log(4.0) + 1.0, 1e-6);
  // use_sliding_window=true без sliding_window — отказ.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"use_sliding_window\":true"), "п", 8));
  // Включённое окно Qwen2: локальные слои — суффикс [max_window_layers, n).
  const HfConfig sliding = llm::serialize::parse_hf_config(
      "{\"model_type\":\"qwen2\",\"vocab_size\":32,\"hidden_size\":8,"
      "\"num_hidden_layers\":4,\"num_attention_heads\":2,"
      "\"num_key_value_heads\":1,\"intermediate_size\":16,"
      "\"rms_norm_eps\":1e-5,\"use_sliding_window\":true,"
      "\"sliding_window\":16,\"max_window_layers\":2}",
      "qwen2", 8);
  LLM_CHECK_EQ(sliding.model.sliding_window, static_cast<int64_t>(16));
  LLM_CHECK_EQ(sliding.model.layer_sliding.size(), static_cast<size_t>(4));
  LLM_CHECK(!sliding.model.layer_is_sliding(0));
  LLM_CHECK(!sliding.model.layer_is_sliding(1));
  LLM_CHECK(sliding.model.layer_is_sliding(2));
  LLM_CHECK(sliding.model.layer_is_sliding(3));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with(",\"hidden_act\":\"gelu\""), "п", 8));
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(with(",\"num_experts\":4"), "п", 8));
}

LLM_TEST(Hf, Qwen2RoundTripThroughForeignLayout) {
  const llm::nn::ModelConfig config = small_qwen2();
  llm::nn::Model source(config, 888);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "llm_qwen2_roundtrip.safetensors";
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  bool saw_q_bias = false;
  bool saw_k_bias = false;
  bool saw_v_bias = false;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "model.layers.0.self_attn.q_proj.bias") {
      saw_q_bias = true;
    }
    if (exported[i].name == "model.layers.0.self_attn.k_proj.bias") {
      saw_k_bias = true;
    }
    if (exported[i].name == "model.layers.0.self_attn.v_proj.bias") {
      saw_v_bias = true;
    }
  }
  LLM_CHECK(saw_q_bias);
  LLM_CHECK(saw_k_bias);
  LLM_CHECK(saw_v_bias);
  llm::serialize::write_safetensors(path, exported);

  const std::string json = llm::serialize::hf_config_json(config);
  const HfConfig read = llm::serialize::parse_hf_config(json, "qwen2",
                                                       config.max_seq_len);
  LLM_CHECK_EQ(read.model_type, std::string("qwen2"));
  LLM_CHECK_MSG(read.model == config,
                "config.json Qwen2 не сошёлся:\n" << read.model.to_string());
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
                  "Qwen2, логит " << i << " разошёлся: " << before.data()[i]
                                  << " против " << after.data()[i]);
  }
  std::remove(path.c_str());
}

LLM_TEST(Hf, Qwen2DebtsRoundTripThroughForeignLayout) {
  // Скользящее окно (суффикс слоёв), mlp_bias и rope_scaling yarn сразу.
  llm::nn::ModelConfig config = small_qwen2();
  config.sliding_window = 4;
  config.layer_sliding.assign(2, 0);
  config.layer_sliding[1] = 1;
  config.mlp_bias = true;
  config.rope_scaling = llm::nn::ModelConfig::RopeScalingKind::kYarn;
  config.rope_scaling_factor = 2.0f;
  config.rope_scaling_original_max = 4;
  config.rope_beta_fast = 32.0f;
  config.rope_beta_slow = 1.0f;
  config.rope_attention_factor =
      static_cast<float>(0.1 * std::log(2.0) + 1.0);
  config.validate();

  llm::nn::Model source(config, 889);
  for (std::size_t p = 0; p < source.parameters().size(); ++p) {
    llm::nn::NamedParameter param = source.parameters()[p];
    llm::Span<float> values = param.value->value().flat();
    for (std::size_t k = 0; k < values.size(); ++k) {
      values[k] = 0.03f * static_cast<float>(
                             static_cast<int>((p * 7 + k) % 5) - 2);
    }
  }
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  bool saw_gate_bias = false;
  bool saw_up_bias = false;
  bool saw_down_bias = false;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name == "model.layers.0.mlp.gate_proj.bias") {
      saw_gate_bias = true;
    }
    if (exported[i].name == "model.layers.0.mlp.up_proj.bias") {
      saw_up_bias = true;
    }
    if (exported[i].name == "model.layers.0.mlp.down_proj.bias") {
      saw_down_bias = true;
    }
  }
  LLM_CHECK(saw_gate_bias);
  LLM_CHECK(saw_up_bias);
  LLM_CHECK(saw_down_bias);

  const std::string path = "llm_qwen2_debts_roundtrip.safetensors";
  const llm::testing::TempFile cleanup(path);
  llm::serialize::write_safetensors(path, exported);
  const std::string json = llm::serialize::hf_config_json(config);
  const HfConfig read = llm::serialize::parse_hf_config(json, "qwen2",
                                                       config.max_seq_len);
  LLM_CHECK_MSG(read.model == config,
                "config.json Qwen2 с долгами не сошёлся:\n"
                    << read.model.to_string() << "\nпротив "
                    << config.to_string());
  LLM_CHECK_EQ(read.model.sliding_window, static_cast<int64_t>(4));
  LLM_CHECK(!read.model.layer_is_sliding(0));
  LLM_CHECK(read.model.layer_is_sliding(1));

  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());
  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                  "Qwen2 debts, логит " << i << " разошёлся: "
                                        << before.data()[i] << " против "
                                        << after.data()[i]);
  }
}

LLM_TEST(Hf, Qwen35RoundTripThroughForeignLayout) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::qwen35();
  config.vocab_size = 64;
  config.max_seq_len = 16;
  config.validate();
  llm::nn::Model source(config, 777);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor before = source.forward(ids, 2, 3).value().contiguous();

  const std::string path = "llm_qwen35_roundtrip.safetensors";
  const llm::testing::TempFile cleanup(path);
  const std::vector<NamedTensor> exported =
      llm::serialize::export_hf_weights(&source);
  bool saw_linear = false;
  bool saw_full = false;
  bool saw_conv = false;
  for (std::size_t i = 0; i < exported.size(); ++i) {
    if (exported[i].name ==
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight") {
      saw_linear = true;
    }
    if (exported[i].name ==
        "model.language_model.layers.3.self_attn.q_proj.weight") {
      saw_full = true;
    }
    if (exported[i].name ==
        "model.language_model.layers.0.linear_attn.conv1d.weight") {
      saw_conv = true;
      LLM_CHECK_EQ(exported[i].value.rank(), 3);
      LLM_CHECK_EQ(exported[i].value.dim(1), static_cast<int64_t>(1));
    }
  }
  LLM_CHECK(saw_linear);
  LLM_CHECK(saw_full);
  LLM_CHECK(saw_conv);
  llm::serialize::write_safetensors(path, exported);

  const std::string json = llm::serialize::hf_config_json(config);
  const HfConfig read = llm::serialize::parse_hf_config(json, "qwen35",
                                                       config.max_seq_len);
  LLM_CHECK_EQ(read.model_type, std::string("qwen3_5"));
  LLM_CHECK_MSG(read.model == config,
                "config.json Qwen3.5 не сошёлся:\n"
                    << read.model.to_string() << "\nпротив "
                    << config.to_string());
  LLM_CHECK_EQ(read.model.full_attention_interval,
               static_cast<int64_t>(4));
  LLM_CHECK_EQ(read.model.partial_rope_dim, static_cast<int64_t>(8));
  LLM_CHECK(read.model.layer_is_linear_attention(0));
  LLM_CHECK(!read.model.layer_is_linear_attention(3));

  llm::nn::Model restored(read.model, 1);
  const SafeTensors file = SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  LLM_CHECK_EQ(report.values_copied, source.parameter_count());
  const llm::Tensor after = restored.forward(ids, 2, 3).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_EXPECT_NEAR(after.data()[i], before.data()[i], 1e-4);
  }
}

// Отсутствие tie_word_embeddings в конфиге Qwen3.5 означает False (значение по
// умолчанию Qwen3_5(Text)Config), а не «связаны», как у Gemma.
LLM_TEST(Hf, Qwen35MissingTieWordEmbeddingsMeansUntied) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::qwen35();
  config.vocab_size = 64;
  config.max_seq_len = 16;
  config.tie_embeddings = true;
  config.validate();
  std::string json = llm::serialize::hf_config_json(config);
  const HfConfig tied =
      llm::serialize::parse_hf_config(json, "qwen35", config.max_seq_len);
  LLM_CHECK(tied.tie_embeddings);
  std::string stripped;
  std::size_t from = 0;
  int removed = 0;
  while (from < json.size()) {
    std::size_t end = json.find('\n', from);
    end = end == std::string::npos ? json.size() : end + 1;
    const std::string line = json.substr(from, end - from);
    if (line.find("tie_word_embeddings") != std::string::npos) {
      ++removed;
    } else {
      stripped += line;
    }
    from = end;
  }
  LLM_CHECK(removed > 0);
  const HfConfig missing = llm::serialize::parse_hf_config(
      stripped, "qwen35", config.max_seq_len);
  LLM_CHECK(!missing.tie_embeddings);
  LLM_CHECK(!missing.model.tie_embeddings);
}

// rope_scaling Gemma 3 (4B+: linear, factor 8) обязан пережить запись
// config.json: раньше писался null, и перечитанная модель считала глобальные
// слои без растяжения позиций.
LLM_TEST(Hf, Gemma3RopeScalingSurvivesConfigRoundTrip) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::gemma3();
  config.vocab_size = 64;
  config.max_seq_len = 64;
  config.rope_scaling = llm::nn::ModelConfig::RopeScalingKind::kLinear;
  config.rope_scaling_factor = 8.0f;
  config.validate();
  const std::string json = llm::serialize::hf_config_json(config);
  const HfConfig read =
      llm::serialize::parse_hf_config(json, "gemma3", config.max_seq_len);
  LLM_CHECK(read.model.rope_scaling ==
            llm::nn::ModelConfig::RopeScalingKind::kLinear);
  LLM_EXPECT_NEAR(read.model.rope_scaling_factor, 8.0, 1e-6);
}

// Признаки Gemma 4 нельзя записать в раскладку HF: экспорт обязан отказать,
// а не отдать неполный набор весов. Пресет Gemma 4 отвергался и прежней
// проверкой форм, а вот Llama с множителями слоёв (layer_output_scale) она
// пропускала.
LLM_TEST(Hf, ExportRejectsGemma4Features) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::gemma4();
  config.vocab_size = 64;
  config.max_seq_len = 16;
  config.validate();
  llm::nn::Model gemma4(config, 1);
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&gemma4));

  llm::nn::ModelConfig llama = llm::nn::ModelConfig::tiny();
  llama.layer_output_scale = true;
  llama.validate();
  llm::nn::Model scaled(llama, 1);
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&scaled));
}

// Исследовательские модули (здесь — event-memory) не имеют места ни в
// раскладке HuggingFace, ни в GGUF: экспорт без отказа записал бы модель без
// этих слоёв.
LLM_TEST(Hf, ExportRejectsExperimentalModules) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::by_name(
      "tessera:event_memory_rank=16,event_memory_layer=1");
  llm::nn::Model model(config, 1);
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&model));
}

LLM_TEST(Hf, ExportRefusesGateWithoutQwen35Layout) {
  // Формат HF ждёт выходной гейт и частичный RoPE только у Qwen3.5: молча
  // записать их как обычный llama-подобный слой значило бы потерять механизм.
  const llm::nn::ModelConfig config = llm::nn::ModelConfig::by_name(
      "bare:n_layers=2,attn_output_gate=true");
  llm::nn::Model model(config, 1);
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&model));
}
