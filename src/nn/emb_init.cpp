#include "nn/emb_init.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "core/check.h"
#include "nn/model.h"

namespace llm {
namespace nn {
namespace {

// 96_a1: LLM_EMB_INIT_BLEND (float 0..1, по умолчанию 1.0 = текущее
// поведение). При alpha=1 файл применяется бит-в-бит без арифметики.
double emb_init_blend_from_env() {
  const char* text = std::getenv("LLM_EMB_INIT_BLEND");
  if (text == nullptr || *text == '\0') {
    return 1.0;
  }
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  LLM_CHECK_MSG(end != text && end != nullptr && *end == '\0',
                "некорректное значение LLM_EMB_INIT_BLEND: '" << text << "'");
  LLM_CHECK_MSG(std::isfinite(value) && value >= 0.0 && value <= 1.0,
                "LLM_EMB_INIT_BLEND должен быть в [0, 1], получено " << value);
  return value;
}

// 96_a1: мягкая инициализация W = alpha * file + (1 - alpha) * seed_scaled,
// где seed_scaled = seed * (rms_file / rms_seed): seed отмасштабирован к тому
// же RMS, что и файл, чтобы blend проверял структуру, а не масштаб.
// При alpha == 1 возвращается file без арифметики (бит-в-бит как раньше).
std::vector<float> blend_emb_table(const std::vector<float>& file_values,
                                   const std::vector<float>& seed_values,
                                   double alpha, double rms_file,
                                   double rms_seed) {
  if (alpha == 1.0) {
    return file_values;
  }
  const int64_t n = static_cast<int64_t>(file_values.size());
  std::vector<float> result(static_cast<std::size_t>(n));
  const double scale = rms_seed > 0.0 ? rms_file / rms_seed : 0.0;
  const double one_minus = 1.0 - alpha;
  for (int64_t i = 0; i < n; ++i) {
    const double v =
        static_cast<double>(file_values[static_cast<std::size_t>(i)]);
    const double s =
        static_cast<double>(seed_values[static_cast<std::size_t>(i)]);
    result[static_cast<std::size_t>(i)] =
        static_cast<float>(alpha * v + one_minus * s * scale);
  }
  return result;
}

}  // namespace

std::vector<float> load_emb_init_file(const std::string& path,
                                      int64_t vocab_size, int64_t dim) {
  LLM_CHECK_MSG(vocab_size > 0 && dim > 0,
                "некорректные размеры emb_init: vocab="
                    << vocab_size << " dim=" << dim);
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть файл emb_init: " << path);
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  const int64_t expected_bytes = vocab_size * dim * 4;
  LLM_CHECK_MSG(
      file_size == static_cast<std::streamoff>(expected_bytes),
      "неверный размер файла emb_init: " << path << " - " << file_size
                                         << " байт, ожидалось "
                                         << expected_bytes << " ("
                                         << vocab_size << "x" << dim
                                         << " float32)");
  file.seekg(0, std::ios::beg);
  std::vector<float> values(static_cast<std::size_t>(vocab_size * dim));
  file.read(reinterpret_cast<char*>(values.data()), expected_bytes);
  LLM_CHECK_MSG(file.good() || file.eof(),
                "не удалось прочитать файл emb_init: " << path);
  for (std::size_t i = 0; i < values.size(); ++i) {
    LLM_CHECK_MSG(std::isfinite(values[i]),
                  "нефинитное значение в emb_init: " << path << ", индекс "
                                                     << i << " = "
                                                     << values[i]);
  }
  return values;
}

void apply_emb_init_from_file(Model* model, const std::string& path,
                              EmbInitStats* stats) {
  LLM_CHECK_MSG(model != nullptr, "apply_emb_init_from_file: model == nullptr");
  const ModelConfig& config = model->config();
  LLM_CHECK_MSG(config.embedding_rank == 0,
                "LLM_EMB_INIT поддерживает только таблицу token_embedding "
                "(vocab x d_model); embedding_rank="
                    << config.embedding_rank);
  const double blend = emb_init_blend_from_env();
  const std::vector<float> file_values =
      load_emb_init_file(path, config.vocab_size, config.d_model);
  const std::vector<float> seed_values = model->token_embedding_values();
  LLM_CHECK_EQ(static_cast<int64_t>(seed_values.size()),
               static_cast<int64_t>(file_values.size()));

  const int64_t n = static_cast<int64_t>(file_values.size());
  double file_sq = 0.0;
  double seed_sq = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double v =
        static_cast<double>(file_values[static_cast<std::size_t>(i)]);
    const double s =
        static_cast<double>(seed_values[static_cast<std::size_t>(i)]);
    file_sq += v * v;
    seed_sq += s * s;
  }
  const double rms_file = std::sqrt(file_sq / static_cast<double>(n));
  const double rms_seed = std::sqrt(seed_sq / static_cast<double>(n));

  const std::vector<float> values =
      blend_emb_table(file_values, seed_values, blend, rms_file, rms_seed);

  EmbInitStats local;
  local.path = path;
  local.vocab_size = config.vocab_size;
  local.dim = config.d_model;
  local.blend = blend;
  local.rms_file = rms_file;
  local.rms_seed = rms_seed;

  double sum_sq = 0.0;
  double dot = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(values[static_cast<std::size_t>(i)]);
    const double s =
        static_cast<double>(seed_values[static_cast<std::size_t>(i)]);
    sum_sq += v * v;
    dot += v * s;
  }
  local.rms = std::sqrt(sum_sq / static_cast<double>(n));
  local.cosine_with_seed =
      (sum_sq > 0.0 && seed_sq > 0.0) ? dot / std::sqrt(sum_sq * seed_sq) : 0.0;

  double min_norm = 0.0;
  double max_norm = 0.0;
  double sum_norm = 0.0;
  for (int64_t row = 0; row < config.vocab_size; ++row) {
    double row_sq = 0.0;
    for (int64_t col = 0; col < config.d_model; ++col) {
      const double v = static_cast<double>(
          values[static_cast<std::size_t>(row * config.d_model + col)]);
      row_sq += v * v;
    }
    const double norm = std::sqrt(row_sq);
    // "Нулевая" строка — токен, не встречавшийся в train: PPMI-строка пуста,
    // SVD оставляет там лишь численный шум порядка 1e-8.
    if (norm < 1e-8) {
      local.zero_rows += 1;
    }
    if (row == 0 || norm < min_norm) {
      min_norm = norm;
    }
    if (row == 0 || norm > max_norm) {
      max_norm = norm;
    }
    sum_norm += norm;
  }
  local.min_row_norm = min_norm;
  local.max_row_norm = max_norm;
  local.mean_row_norm =
      sum_norm / static_cast<double>(config.vocab_size > 0 ? config.vocab_size : 1);

  model->set_token_embedding_values(values);
  if (!config.tie_embeddings) {
    // 96_a1: untied-модель — та же матрица (с тем же blend) применяется к
    // lm_head; при alpha=1 lm_head получает ровно file_values.
    const std::vector<float> lm_seed = model->lm_head_values();
    LLM_CHECK_EQ(static_cast<int64_t>(lm_seed.size()),
                 static_cast<int64_t>(file_values.size()));
    double lm_seed_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double s =
          static_cast<double>(lm_seed[static_cast<std::size_t>(i)]);
      lm_seed_sq += s * s;
    }
    const double lm_rms_seed = std::sqrt(lm_seed_sq / static_cast<double>(n));
    const std::vector<float> lm_values =
        blend_emb_table(file_values, lm_seed, blend, rms_file, lm_rms_seed);
    model->set_lm_head_values(lm_values);
  }
  if (stats != nullptr) {
    *stats = local;
  }
}

}  // namespace nn
}  // namespace llm
