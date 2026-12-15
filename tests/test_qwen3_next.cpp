// Чтение файлов Qwen3-Next (model_type qwen3_next).
//
// Вычисление то же, что у Qwen3.5: классы внимания, нормировок и дельта-правила
// двух modeling-файлов совпадают построчно. Отличаются поля описания (шаг
// разреженных слоёв, норма весов роутера, список плотных слоёв) и раскладка
// линейных проекций: in_proj_qkvz и in_proj_ba слиты и перемешаны по группам
// ключей. Ожидаемое здесь написано по тексту fix_query_key_value_ordering
// (modeling_qwen3_next.py), а не взято из кода импорта.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/ops.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

// Малая модель: четыре слоя, полное внимание каждый второй; линейный слой — две
// группы ключей по две головы значений.
std::string next_config(const std::string& extra) {
  return std::string("{") +
         "\"architectures\":[\"Qwen3NextForCausalLM\"],"
         "\"model_type\":\"qwen3_next\","
         "\"vocab_size\":16,\"hidden_size\":16,\"intermediate_size\":8,"
         "\"num_hidden_layers\":4,\"num_attention_heads\":4,"
         "\"num_key_value_heads\":2,\"head_dim\":8,\"rms_norm_eps\":1e-06,"
         "\"max_position_embeddings\":64,\"tie_word_embeddings\":false,"
         "\"partial_rotary_factor\":0.25,\"rope_theta\":10000.0,"
         "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,"
         "\"linear_key_head_dim\":4,\"linear_value_head_dim\":4,"
         "\"linear_conv_kernel_dim\":4,\"full_attention_interval\":2,"
         "\"num_experts\":4,\"num_experts_per_tok\":2,"
         "\"moe_intermediate_size\":8,\"shared_expert_intermediate_size\":8,"
         "\"decoder_sparse_step\":1,\"norm_topk_prob\":true," +
         extra + "\"mlp_only_layers\":[]}";
}

void fill_all(std::vector<llm::nn::NamedParameter>* params, std::uint64_t seed,
              float factor) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    llm::nn::NamedParameter& p = (*params)[i];
    if (p.value == nullptr || p.name.find("norm") != std::string::npos ||
        p.name.find("decay_log") != std::string::npos ||
        p.name.find("decay_bias") != std::string::npos) {
      continue;
    }
    llm::Tensor& target = p.value->value();
    const llm::Tensor values = random_tensor(target.shape(), ++seed);
    for (int64_t k = 0; k < target.numel(); ++k) {
      target.data()[k] = values.data()[k] * factor;
    }
  }
}

const NamedTensor* find_tensor(const std::vector<NamedTensor>& list,
                               const std::string& name) {
  for (std::size_t i = 0; i < list.size(); ++i) {
    if (list[i].name == name) {
      return &list[i];
    }
  }
  return nullptr;
}

// Строки слитых матриц по тексту fix_query_key_value_ordering: выход режется
// на (группы, 2 * dk + 2 * r * dv), в группе подряд q, k, v, z.
struct FusedRows {
  std::vector<int64_t> q, k, v, z, b, a;
};

FusedRows rows_by_view_and_split(int64_t groups, int64_t dk, int64_t dv,
                                 int64_t values_per_group) {
  FusedRows rows;
  const int64_t width = 2 * dk + 2 * values_per_group * dv;
  for (int64_t g = 0; g < groups; ++g) {
    int64_t at = g * width;
    for (int64_t i = 0; i < dk; ++i) rows.q.push_back(at++);
    for (int64_t i = 0; i < dk; ++i) rows.k.push_back(at++);
    for (int64_t i = 0; i < values_per_group * dv; ++i) rows.v.push_back(at++);
    for (int64_t i = 0; i < values_per_group * dv; ++i) rows.z.push_back(at++);
  }
  const int64_t ba_width = 2 * values_per_group;
  for (int64_t g = 0; g < groups; ++g) {
    int64_t at = g * ba_width;
    for (int64_t i = 0; i < values_per_group; ++i) rows.b.push_back(at++);
    for (int64_t i = 0; i < values_per_group; ++i) rows.a.push_back(at++);
  }
  return rows;
}

// Обратное преобразование для файла: из четырёх наших матриц (в раскладке
// Qwen3.5, строки — выходные каналы) собирает слитые Qwen3-Next. Строится
// заполнением по тем же таблицам строк, но в обратную сторону.
void fuse(const llm::Tensor& qkv, const llm::Tensor& z, const llm::Tensor& b,
          const llm::Tensor& a, int64_t groups, int64_t dk, int64_t dv,
          int64_t per_group, llm::Tensor* qkvz, llm::Tensor* ba) {
  const FusedRows rows = rows_by_view_and_split(groups, dk, dv, per_group);
  const int64_t key_dim = groups * dk;
  *qkvz = llm::Tensor::zeros(llm::Shape({qkv.dim(0) + z.dim(0), qkv.dim(1)}));
  for (std::size_t i = 0; i < rows.q.size(); ++i) {
    for (int64_t c = 0; c < qkv.dim(1); ++c) {
      (*qkvz)(rows.q[i], c) = qkv(static_cast<int64_t>(i), c);
      (*qkvz)(rows.k[i], c) = qkv(key_dim + static_cast<int64_t>(i), c);
    }
  }
  for (std::size_t i = 0; i < rows.v.size(); ++i) {
    for (int64_t c = 0; c < qkv.dim(1); ++c) {
      (*qkvz)(rows.v[i], c) = qkv(2 * key_dim + static_cast<int64_t>(i), c);
      (*qkvz)(rows.z[i], c) = z(static_cast<int64_t>(i), c);
    }
  }
  *ba = llm::Tensor::zeros(llm::Shape({b.dim(0) + a.dim(0), b.dim(1)}));
  for (std::size_t i = 0; i < rows.b.size(); ++i) {
    for (int64_t c = 0; c < b.dim(1); ++c) {
      (*ba)(rows.b[i], c) = b(static_cast<int64_t>(i), c);
      (*ba)(rows.a[i], c) = a(static_cast<int64_t>(i), c);
    }
  }
}

}  // namespace

LLM_TEST(Qwen3Next, ConfigIsReadWithClassDefaultsAndRefusals) {
  const HfConfig config =
      llm::serialize::parse_hf_config(next_config(""), "next", 64);
  LLM_CHECK(config.fused_linear_projections);
  LLM_CHECK_EQ(config.model.n_layers, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.full_attention_period, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.model.linear_key_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.model.linear_value_heads, static_cast<int64_t>(4));
  LLM_CHECK(config.model.qk_norm && config.model.zero_centered_norm &&
            config.model.attention_output_gate);
  LLM_CHECK_EQ(config.model.moe_experts, static_cast<int64_t>(4));
  LLM_CHECK(config.model.moe_normalize_weights);
  LLM_CHECK_EQ(config.model.moe_period, static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.model.rope_rotary_dim, static_cast<int64_t>(2));
  LLM_CHECK(!config.tie_embeddings);
  LLM_CHECK_EQ(config.architecture, std::string("Qwen3NextForCausalLM"));

  // Умолчания класса: четверть поворота, интервал 4, 512 экспертов по десять,
  // норма весов включена, плотный FFN шириной 5632 (голова 256 задана).
  const std::string bare =
      "{\"model_type\":\"qwen3_next\",\"vocab_size\":16,\"hidden_size\":4096,"
      "\"num_hidden_layers\":8,\"num_attention_heads\":16,"
      "\"num_key_value_heads\":2,\"rms_norm_eps\":1e-06}";
  const HfConfig defaults = llm::serialize::parse_hf_config(bare, "next", 64);
  LLM_CHECK_EQ(defaults.model.full_attention_period, static_cast<int64_t>(4));
  LLM_CHECK_EQ(defaults.model.moe_experts, static_cast<int64_t>(512));
  LLM_CHECK_EQ(defaults.model.moe_experts_per_token, static_cast<int64_t>(10));
  LLM_CHECK_EQ(defaults.model.moe_hidden, static_cast<int64_t>(512));
  LLM_CHECK_EQ(defaults.model.moe_shared_hidden, static_cast<int64_t>(512));
  LLM_CHECK_EQ(defaults.model.ffn_hidden, static_cast<int64_t>(5632));
  LLM_CHECK(defaults.model.moe_normalize_weights);
  LLM_CHECK_EQ(defaults.model.linear_key_head_dim, static_cast<int64_t>(128));
  LLM_CHECK_EQ(defaults.model.linear_value_heads, static_cast<int64_t>(32));

  // Схема плотных слоёв: шаг и список вида 0..k-1.
  std::string stepped_text = next_config("");
  stepped_text.replace(stepped_text.find("\"decoder_sparse_step\":1"), 23,
                       "\"decoder_sparse_step\":2");
  const HfConfig stepped =
      llm::serialize::parse_hf_config(stepped_text, "next", 64);
  LLM_CHECK_EQ(stepped.model.moe_period, static_cast<int64_t>(2));

  const auto parse = [](const std::string& text) {
    return llm::serialize::parse_hf_config(text, "next", 64);
  };
  // Модули MTP: число — num_nextn_predict_layers (умолчание один); имя поля
  // Qwen3.5 у этого семейства неизвестно и отвергается.
  LLM_CHECK_EQ(parse(next_config("")).mtp_modules_in_file,
               static_cast<int64_t>(1));
  LLM_CHECK_EQ(
      parse(next_config("\"num_nextn_predict_layers\":2,")).mtp_modules_in_file,
      static_cast<int64_t>(2));
  LLM_CHECK_EQ(
      parse(next_config("\"num_nextn_predict_layers\":0,")).mtp_modules_in_file,
      static_cast<int64_t>(0));
  LLM_EXPECT_THROWS(parse(next_config("\"num_nextn_predict_layers\":-1,")));
  LLM_EXPECT_THROWS(parse(next_config("\"mtp_num_hidden_layers\":1,")));
  // Нулевое число экспертов — слой без FFN у такого класса не выражается.
  std::string zero = next_config("");
  zero.replace(zero.find("\"num_experts\":4"), 15, "\"num_experts\":0");
  LLM_EXPECT_THROWS(parse(zero));
  // Плотные слои не в начале стека одной границей не описываются.
  std::string middle = next_config("");
  middle.replace(middle.find("\"mlp_only_layers\":[]"), 20,
                 "\"mlp_only_layers\":[1]");
  LLM_EXPECT_THROWS(parse(middle));
  std::string prefix = next_config("");
  prefix.replace(prefix.find("\"mlp_only_layers\":[]"), 20,
                 "\"mlp_only_layers\":[0]");
  LLM_CHECK_EQ(parse(prefix).model.moe_first_dense, static_cast<int64_t>(1));
}

LLM_TEST(Qwen3Next, FusedProjectionsFollowTheViewAndSplitOfTheSource) {
  // Таблица строк по тексту fix_query_key_value_ordering, на маленьком случае:
  // две группы, по две головы значений, dk = dv = 1. Каждая группа — шесть
  // строк (q, k, v0, v1, z0, z1), ba — по четыре (b0, b1, a0, a1).
  const FusedRows r = rows_by_view_and_split(2, 1, 1, 2);
  LLM_CHECK((r.q == std::vector<int64_t>{0, 6}));
  LLM_CHECK((r.k == std::vector<int64_t>{1, 7}));
  LLM_CHECK((r.v == std::vector<int64_t>{2, 3, 8, 9}));
  LLM_CHECK((r.z == std::vector<int64_t>{4, 5, 10, 11}));
  LLM_CHECK((r.b == std::vector<int64_t>{0, 1, 4, 5}));
  LLM_CHECK((r.a == std::vector<int64_t>{2, 3, 6, 7}));
}

LLM_TEST(Qwen3Next, FileWithFusedProjectionsGivesTheSameModel) {
  const HfConfig config =
      llm::serialize::parse_hf_config(next_config(""), "next", 64);
  llm::nn::Model source(config.model, 9393);
  std::vector<llm::nn::NamedParameter> weights = source.parameters();
  fill_all(&weights, 8000, 1.2f);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6, 11, 12, 13};
  const llm::Tensor before = source.forward(ids, 1, 12).value().contiguous();

  // Файл в раскладке Qwen3.5, у линейных слоёв — слитый по-своему.
  std::vector<NamedTensor> plain = llm::serialize::export_hf_weights(&source);
  std::vector<NamedTensor> file;
  const int64_t groups = config.model.linear_k_heads();
  const int64_t dk = config.model.linear_k_head_dim();
  const int64_t dv = config.model.linear_v_head_dim();
  const int64_t per_group = config.model.linear_v_heads() / groups;
  int64_t fused_layers = 0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    const std::string& name = plain[i].name;
    const std::string tail = ".linear_attn.in_proj_qkv.weight";
    if (name.size() > tail.size() &&
        name.compare(name.size() - tail.size(), tail.size(), tail) == 0) {
      const std::string base = name.substr(0, name.size() - tail.size());
      const NamedTensor* z =
          find_tensor(plain, base + ".linear_attn.in_proj_z.weight");
      const NamedTensor* b =
          find_tensor(plain, base + ".linear_attn.in_proj_b.weight");
      const NamedTensor* a =
          find_tensor(plain, base + ".linear_attn.in_proj_a.weight");
      LLM_CHECK(z != nullptr && b != nullptr && a != nullptr);
      llm::Tensor qkvz;
      llm::Tensor ba;
      fuse(plain[i].value.contiguous(), z->value.contiguous(),
           b->value.contiguous(), a->value.contiguous(), groups, dk, dv,
           per_group, &qkvz, &ba);
      NamedTensor fused_qkvz;
      fused_qkvz.name = base + ".linear_attn.in_proj_qkvz.weight";
      fused_qkvz.value = qkvz;
      NamedTensor fused_ba;
      fused_ba.name = base + ".linear_attn.in_proj_ba.weight";
      fused_ba.value = ba;
      file.push_back(fused_qkvz);
      file.push_back(fused_ba);
      ++fused_layers;
      continue;
    }
    if (name.find(".linear_attn.in_proj_") != std::string::npos) {
      continue;  // z, b, a вошли в слитые
    }
    file.push_back(plain[i]);
  }
  LLM_CHECK_EQ(fused_layers, static_cast<int64_t>(2));

  const std::string path = "/tmp/llm_qwen3_next.safetensors";
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model restored(config.model, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &restored);
  LLM_CHECK_MSG(report.unused.empty(),
                "не прочитано: " << (report.unused.empty() ? std::string()
                                                           : report.unused[0]));
  const llm::Tensor after = restored.forward(ids, 1, 12).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i], "логит " << i);
  }
  // Слитый файл при описании без признака слитости не читается: имена других.
  HfConfig as_plain = config;
  as_plain.fused_linear_projections = false;
  llm::nn::Model other(config.model, 1);
  LLM_EXPECT_THROWS(
      llm::serialize::import_hf_weights(loaded, as_plain, &other));
  // Слитая матрица не той формы отвергается — любая из двух, и короче, и
  // длиннее нужного: лишняя строка не вызвала бы выхода за границы, и поймать
  // её может только сверка формы.
  for (const char* which : {"in_proj_ba", "in_proj_qkvz"}) {
    for (int grow = 0; grow < 2; ++grow) {
      std::vector<NamedTensor> broken = file;
      for (std::size_t i = 0; i < broken.size(); ++i) {
        if (broken[i].name.find(which) == std::string::npos) {
          continue;
        }
        const llm::Tensor old = broken[i].value.contiguous();
        const int64_t rows = old.dim(0) + (grow == 1 ? 1 : -1);
        llm::Tensor changed =
            llm::Tensor::zeros(llm::Shape({rows, old.dim(1)}));
        for (int64_t r = 0; r < std::min(rows, old.dim(0)); ++r) {
          for (int64_t c = 0; c < old.dim(1); ++c) {
            changed(r, c) = old(r, c);
          }
        }
        broken[i].value = changed;
        break;
      }
      llm::serialize::write_safetensors(path, broken);
      const llm::serialize::SafeTensors loaded_broken =
          llm::serialize::SafeTensors::load(path);
      llm::nn::Model third(config.model, 1);
      LLM_EXPECT_THROWS(
          llm::serialize::import_hf_weights(loaded_broken, config, &third));
    }
  }
  std::remove(path.c_str());
}

LLM_TEST(Qwen3Next, MtpModuleIsReadAndFollowsTheQwen35Layout) {
  HfConfig config =
      llm::serialize::parse_hf_config(next_config(""), "next", 64);
  // Модуль объявлен, но не включён, пока не запрошен.
  LLM_CHECK_EQ(config.model.mtp_depth, static_cast<int64_t>(0));
  llm::serialize::request_mtp(&config, 1, 0.3f);
  LLM_CHECK_EQ(config.model.mtp_depth, static_cast<int64_t>(1));
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&config, 2, 0.3f));

  llm::nn::Model source(config.model, 9494);
  std::vector<llm::nn::NamedParameter> weights = source.parameters();
  fill_all(&weights, 8500, 1.2f);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8};
  const llm::autograd::NoGradGuard no_grad;
  const auto mtp_logits = [&](const llm::nn::Model& model) {
    const int64_t length = static_cast<int64_t>(ids.size());
    llm::autograd::Var previous = model.hidden_states(ids, 1, length);
    const std::vector<int32_t> shifted(ids.begin() + 1, ids.end());
    previous =
        model.mtp_hidden(1, llm::autograd::slice(previous, 1, 0, length - 1),
                         shifted, 1, length - 1);
    return model.output_logits(previous).value().contiguous();
  };
  const llm::Tensor before = mtp_logits(source);

  // Файл: выгрузка (слои с слитыми проекциями, как в настоящем Qwen3-Next) плюс
  // модуль под mtp.* — имена те же, что у Qwen3.5 (qwen3_next_mtp.py).
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  const char* const names[] = {"mtp.fc.weight",
                               "mtp.norm.weight",
                               "mtp.pre_fc_norm_hidden.weight",
                               "mtp.pre_fc_norm_embedding.weight",
                               "mtp.layers.0.self_attn.q_proj.weight",
                               "mtp.layers.0.mlp.gate.weight",
                               "mtp.layers.0.mlp.shared_expert_gate.weight"};
  for (const char* name : names) {
    LLM_CHECK_MSG(find_tensor(plain, name) != nullptr,
                  "в выгрузке нет " << name);
  }
  std::vector<NamedTensor> file;
  const int64_t groups = config.model.linear_k_heads();
  const int64_t dk = config.model.linear_k_head_dim();
  const int64_t dv = config.model.linear_v_head_dim();
  const int64_t per_group = config.model.linear_v_heads() / groups;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    const std::string& name = plain[i].name;
    const std::string tail = ".linear_attn.in_proj_qkv.weight";
    if (name.size() > tail.size() &&
        name.compare(name.size() - tail.size(), tail.size(), tail) == 0) {
      const std::string base = name.substr(0, name.size() - tail.size());
      llm::Tensor qkvz;
      llm::Tensor ba;
      fuse(plain[i].value.contiguous(),
           find_tensor(plain, base + ".linear_attn.in_proj_z.weight")
               ->value.contiguous(),
           find_tensor(plain, base + ".linear_attn.in_proj_b.weight")
               ->value.contiguous(),
           find_tensor(plain, base + ".linear_attn.in_proj_a.weight")
               ->value.contiguous(),
           groups, dk, dv, per_group, &qkvz, &ba);
      NamedTensor fused_qkvz;
      fused_qkvz.name = base + ".linear_attn.in_proj_qkvz.weight";
      fused_qkvz.value = qkvz;
      NamedTensor fused_ba;
      fused_ba.name = base + ".linear_attn.in_proj_ba.weight";
      fused_ba.value = ba;
      file.push_back(fused_qkvz);
      file.push_back(fused_ba);
      continue;
    }
    if (name.find(".linear_attn.in_proj_") != std::string::npos) continue;
    file.push_back(plain[i]);
  }
  const std::string path = "/tmp/llm_qwen3_next_mtp.safetensors";
  llm::serialize::write_safetensors(path, file);
  llm::nn::Model restored(config.model, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(llm::serialize::SafeTensors::load(path),
                                        config, &restored);
  LLM_CHECK_MSG(report.unused.empty(),
                "не прочитано: " << (report.unused.empty() ? std::string()
                                                           : report.unused[0]));
  const llm::Tensor after = mtp_logits(restored);
  double spread = 0.0;
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i], "логит модуля " << i);
    spread = std::max(spread, static_cast<double>(std::fabs(before.data()[i] -
                                                            before.data()[0])));
  }
  LLM_CHECK_MSG(spread > 1e-3, "логиты модуля почти одинаковы");
  std::remove(path.c_str());

  // Без модуля в файле при включённом MTP — отказ чтения, а не молчаливый
  // нуль.
  std::vector<NamedTensor> without;
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name.compare(0, 4, "mtp.") != 0) without.push_back(file[i]);
  llm::serialize::write_safetensors(path, without);
  llm::nn::Model lacking(config.model, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(
      llm::serialize::SafeTensors::load(path), config, &lacking));
  std::remove(path.c_str());

  // Шаг разреженных слоёв не один или плотные первые слои: FFN модуля у них
  // выбирается иначе, и запрос отвергается.
  std::string stepped_text = next_config("");
  stepped_text.replace(stepped_text.find("\"decoder_sparse_step\":1"), 23,
                       "\"decoder_sparse_step\":2");
  HfConfig stepped = llm::serialize::parse_hf_config(stepped_text, "next", 64);
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&stepped, 1, 0.3f));
  std::string dense_text = next_config("");
  dense_text.replace(dense_text.find("\"mlp_only_layers\":[]"), 20,
                     "\"mlp_only_layers\":[0]");
  HfConfig dense = llm::serialize::parse_hf_config(dense_text, "next", 64);
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&dense, 1, 0.3f));
}
