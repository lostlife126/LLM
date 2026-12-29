// Обучение модели с нуля на своём тексте.
//
// Запуск:
//   train <корпус.txt> <словарь.bpe> [пресет] [шагов] [батч]
//         [дропаут] [зерно] [выход.llmw]
//
// Пресет задаёт форму и архитектуру модели: ablation, nano, tiny, small
// (Llama-style), gemma1, gemma2, gemma3, gemma4 (Gemma), qwen3 (Qwen3),
// qwen35 (Qwen3.5), qwen2 (Qwen2/Qwen2.5) или Tessera (tessera,
// tessera_long, tessera_hybrid, tessera_shared, tessera_wide,
// tessera_wide_hd64). К имени пресета можно
// добавить скалярные overrides: например, "tessera:v_norm=false" или
// "tessera:v_norm=false,sandwich_norm=true". Размер
// словаря берётся из файла словаря, а не из пресета — иначе они разошлись
// бы молча.
//
// После обучения рядом с чекпоинтом пишутся:
//   <чекпоинт>.metrics.json    — полная сводка (конфиг, параметры, диагностика,
//                                финальная валидация, происхождение прогона);
//   <чекпоинт>.history.csv     — траектория по шагам (loss, lr, grad norm,
//                                update ratio, тайминги, нормы по группам);
//   <чекпоинт>.validation.csv  — история замеров на проверочной выборке;
//   <чекпоинт>.layers.csv      — послойная сводка на конце прогона.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
// rpcndr.h тянет макрос small -> char и ломает ModelConfig::small().
#undef small
#endif

#include "core/check.h"
#include "core/cpu.h"
#include "core/thread_pool.h"
#include "read_file.h"
#include "data/dataset.h"
#include "nn/model.h"
#include "nn/emb_init.h"
#include "serialize/checkpoint.h"
#include "tokenizer/bpe.h"
#include "train/resume.h"
#include "train/trainer.h"

namespace {

std::string json_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      // пропускаем
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string csv_number(double value) {
  if (!std::isfinite(value)) {
    return std::string();
  }
  std::ostringstream out;
  out.precision(9);
  out << value;
  return out.str();
}

void write_json_number(std::ofstream* out, double value) {
  if (std::isfinite(value)) {
    *out << value;
  } else {
    *out << "null";
  }
}

const char* norm_name(llm::nn::NormKind kind) {
  if (kind == llm::nn::NormKind::kLayerNorm) {
    return "layernorm";
  }
  if (kind == llm::nn::NormKind::kGemmaRmsNorm) {
    return "gemma_rmsnorm";
  }
  return "rmsnorm";
}

const char* ffn_name(llm::nn::FfnKind kind) {
  if (kind == llm::nn::FfnKind::kGeluMlp) {
    return "gelu_mlp";
  }
  if (kind == llm::nn::FfnKind::kGeGlu) {
    return "geglu";
  }
  return "swiglu";
}

void write_float_array(std::ofstream* out, const std::vector<float>& values) {
  *out << "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      *out << ", ";
    }
    write_json_number(out, values[i]);
  }
  *out << "]";
}

// --- Хеши и метаданные запуска ---

uint64_t fnv1a64(const void* data, std::size_t bytes) {
  const unsigned char* raw = static_cast<const unsigned char*>(data);
  uint64_t hash = 1469598103934665603ULL;
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= static_cast<uint64_t>(raw[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

uint64_t fnv1a64_string(const std::string& text) {
  return fnv1a64(text.data(), text.size());
}

uint64_t fnv1a64_file(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  if (!file.good()) {
    return 0;
  }
  char chunk[65536];
  uint64_t hash = 1469598103934665603ULL;
  while (file.good()) {
    file.read(chunk, sizeof(chunk));
    const std::streamsize got = file.gcount();
    for (std::streamsize i = 0; i < got; ++i) {
      hash ^= static_cast<unsigned char>(chunk[i]);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

std::string hex_u64(uint64_t value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%016llx",
                static_cast<unsigned long long>(value));
  return std::string(buffer);
}

std::string capture_command(const char* command) {
#if defined(_WIN32)
  FILE* pipe = _popen(command, "r");
#else
  FILE* pipe = popen(command, "r");
#endif
  if (pipe == nullptr) {
    return std::string();
  }
  std::string out;
  char buffer[512];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    out += buffer;
  }
#if defined(_WIN32)
  _pclose(pipe);
#else
  pclose(pipe);
#endif
  while (!out.empty() &&
         (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
    out.pop_back();
  }
  return out;
}

std::string current_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm local_time;
#if defined(_WIN32)
  localtime_s(&local_time, &now);
#else
  localtime_r(&now, &local_time);
#endif
  char buffer[64];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S", &local_time);
  return std::string(buffer);
}

std::string compiler_string() {
  char buffer[128];
#if defined(_MSC_VER)
  std::snprintf(buffer, sizeof(buffer), "MSVC _MSC_VER=%d", _MSC_VER);
#elif defined(__clang__)
  std::snprintf(buffer, sizeof(buffer), "clang %s", __clang_version__);
#elif defined(__GNUC__)
  std::snprintf(buffer, sizeof(buffer), "gcc %s", __VERSION__);
#else
  std::snprintf(buffer, sizeof(buffer), "unknown");
#endif
  return std::string(buffer);
}

std::string build_flags_string() {
  std::string flags;
#ifdef NDEBUG
  flags += "NDEBUG;";
#else
  flags += "DEBUG;";
#endif
#ifdef _DEBUG
  flags += "_DEBUG;";
#endif
#ifdef __AVX2__
  flags += "__AVX2__;";
#endif
#ifdef __AVX512F__
  flags += "__AVX512F__;";
#endif
  flags += "compile=";
  flags += __DATE__;
  flags += " ";
  flags += __TIME__;
  return flags;
}

std::string command_line_string(int argc, char** argv) {
  std::string out;
  for (int i = 0; i < argc; ++i) {
    if (i != 0) {
      out += " ";
    }
    const std::string arg = argv[i] == nullptr ? std::string() : argv[i];
    if (arg.empty() || arg.find_first_of(" \t\"") != std::string::npos) {
      out += "\"";
      for (std::size_t j = 0; j < arg.size(); ++j) {
        if (arg[j] == '"') {
          out += "\\\"";
        } else {
          out.push_back(arg[j]);
        }
      }
      out += "\"";
    } else {
      out += arg;
    }
  }
  return out;
}

int64_t peak_rss_bytes() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters;
  std::memset(&counters, 0, sizeof(counters));
  if (GetProcessMemoryInfo(GetCurrentProcess(), &counters,
                           static_cast<DWORD>(sizeof(counters))) != 0) {
    return static_cast<int64_t>(counters.PeakWorkingSetSize);
  }
  return 0;
#elif defined(__linux__)
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.compare(0, 6, "VmHWM:") == 0) {
      std::istringstream values(line.substr(6));
      int64_t kilobytes = 0;
      values >> kilobytes;
      return kilobytes * 1024;
    }
  }
  return 0;
#else
  return 0;
#endif
}

std::string platform_string() {
#if defined(_WIN32)
  return "windows";
#elif defined(__linux__)
  return "linux";
#elif defined(__APPLE__)
  return "macos";
#else
  return "unknown";
#endif
}

struct RunInfo {
  std::string command_line;
  std::string timestamp;
  std::string platform;
  std::string compiler;
  std::string build_flags;
  std::string cpu_features;
  std::string git_commit;
  bool git_dirty = false;
  int64_t threads = 0;
  int64_t hardware_threads = 0;
  int64_t env_threads = 0;
  uint64_t corpus_fnv1a64 = 0;
  uint64_t vocab_fnv1a64 = 0;
  uint64_t config_fnv1a64 = 0;
  int64_t peak_rss_bytes = 0;
};

RunInfo collect_run_info(int argc, char** argv, const std::string& corpus_path,
                         const std::string& vocab_path,
                         const llm::nn::ModelConfig& config) {
  RunInfo info;
  info.command_line = command_line_string(argc, argv);
  info.timestamp = current_timestamp();
  info.platform = platform_string();
  info.compiler = compiler_string();
  info.build_flags = build_flags_string();
  info.cpu_features = llm::cpu_features().to_string();
  info.threads = llm::parallel_width();
  info.hardware_threads = llm::detect_core_count();
  const char* env_threads = std::getenv("LLM_THREADS");
  info.env_threads =
      env_threads != nullptr ? std::atoll(env_threads) : 0;
#if defined(_WIN32)
  info.git_commit = capture_command("git rev-parse HEAD 2>NUL");
  info.git_dirty = !capture_command("git status --porcelain 2>NUL").empty();
#else
  info.git_commit = capture_command("git rev-parse HEAD 2>/dev/null");
  info.git_dirty = !capture_command("git status --porcelain 2>/dev/null").empty();
#endif
  info.corpus_fnv1a64 = fnv1a64_file(corpus_path);
  info.vocab_fnv1a64 = fnv1a64_file(vocab_path);
  info.config_fnv1a64 = fnv1a64_string(config.to_string());
  info.peak_rss_bytes = peak_rss_bytes();
  return info;
}

// --- Аналитическая оценка FLOPs по компонентам ---

struct FlopsBreakdown {
  double linear_train = 0.0;           // 6 * N * T по матричным весам
  double attention_core_train = 0.0;   // QK^T и AV полного внимания
  double linear_attention_train = 0.0; // оценка рекуррентного GDN-ядра
  double total_train = 0.0;
};

FlopsBreakdown analytic_flops(const llm::nn::ModelConfig& config,
                              const llm::train::TrainConfig& train_config,
                              const llm::train::TrainReport& report,
                              int64_t total_parameters) {
  FlopsBreakdown result;
  const double tokens = static_cast<double>(report.tokens_processed);
  result.linear_train =
      6.0 * static_cast<double>(total_parameters) * tokens;
  const int64_t seq =
      train_config.seq_len > 0 ? train_config.seq_len : config.max_seq_len;
  if (seq <= 1 || tokens <= 0.0) {
    result.total_train = result.linear_train;
    return result;
  }
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    if (config.has_qwen35_features() &&
        config.layer_is_linear_attention(layer)) {
      // Оценка fwd+bwd рекуррентного ядра: затухание, чтение памяти, delta,
      // запись состояния и чтение выхода — порядка 12*kd*vd FLOPs на голову
      // значения на токен; fwd+bwd ~ 3x.
      const double n_v = static_cast<double>(config.linear_num_value_heads);
      const double kd = static_cast<double>(config.linear_key_head_dim);
      const double vd = static_cast<double>(config.linear_value_head_dim);
      result.linear_attention_train += 3.0 * 12.0 * n_v * kd * vd * tokens;
      continue;
    }
    int64_t window = seq;
    if (config.layer_is_sliding(layer) && config.sliding_window > 0 &&
        config.sliding_window < window) {
      window = config.sliding_window;
    }
    double visible_pairs = 0.0;
    if (window >= seq) {
      visible_pairs = static_cast<double>(seq) * (seq + 1) / 2.0;
    } else {
      visible_pairs = static_cast<double>(window) * (window + 1) / 2.0 +
                      static_cast<double>(seq - window) * window;
    }
    const double heads = static_cast<double>(config.n_heads);
    const double head_dim =
        static_cast<double>(config.layer_head_dim_at(layer));
    // QK^T + AV: 4 * head_dim FLOPs на пару (запрос, видимый ключ).
    result.attention_core_train +=
        3.0 * 4.0 * heads * head_dim * (visible_pairs / seq) * tokens;
  }
  result.total_train =
      result.linear_train + result.attention_core_train +
      result.linear_attention_train;
  return result;
}

// --- Запись CSV-историй ---

void write_history_csv(const llm::train::TrainReport& report,
                       const std::string& path) {
  std::ofstream out(path.c_str());
  LLM_CHECK_MSG(out.good(), "не удалось открыть историю: " << path);
  out << "step,train_loss,learning_rate,grad_norm,grad_clipped,grad_cosine,"
         "update_ratio,step_seconds,forward_seconds,backward_seconds,"
         "optimizer_seconds";
  for (std::size_t g = 0; g < report.group_names.size(); ++g) {
    out << ",grad_group_" << report.group_names[g];
  }
  out << "\n";
  const std::size_t rows = report.train_loss.size();
  for (std::size_t i = 0; i < rows; ++i) {
    out << (report.resumed_from + static_cast<int64_t>(i) + 1) << ","
        << csv_number(report.train_loss[i]) << ","
        << csv_number(report.learning_rate[i]) << ","
        << csv_number(report.grad_norm[i]) << ","
        << (report.grad_was_clipped[i] != 0 ? 1 : 0) << ","
        << csv_number(report.grad_cosine[i]) << ","
        << csv_number(report.update_ratio[i]) << ","
        << csv_number(report.step_seconds[i]) << ","
        << csv_number(report.forward_seconds[i]) << ","
        << csv_number(report.backward_seconds[i]) << ","
        << csv_number(report.optimizer_seconds[i]);
    for (std::size_t g = 0; g < report.group_grad_norms.size(); ++g) {
      const std::vector<float>& column = report.group_grad_norms[g];
      out << "," << (i < column.size() ? csv_number(column[i]) : std::string());
    }
    out << "\n";
  }
}

void write_validation_csv(const llm::train::TrainReport& report,
                          const std::string& path) {
  std::ofstream out(path.c_str());
  LLM_CHECK_MSG(out.good(),
                "не удалось открыть историю валидации: " << path);
  int64_t positions = 0;
  if (!report.validation_history.empty()) {
    positions = static_cast<int64_t>(
        report.validation_history.back().loss_by_position.size());
  }
  out << "step,elapsed_seconds,seconds,batches,tokens,loss,accuracy,"
         "top5_accuracy,top10_accuracy,mrr,mean_rank,prediction_entropy,log_z,"
         "ece,brier,bits_per_byte,batch_loss_std,batch_loss_min,"
         "batch_loss_max,batch_loss_p10,batch_loss_p50,batch_loss_p90,"
         "ci95_low,ci95_high,loss_top10_tokens,loss_top100_tokens,"
         "loss_tail_tokens,fraction_top10_tokens,fraction_top100_tokens,"
         "fraction_tail_tokens,loss_q0,loss_q1,loss_q2,loss_q3,"
         "context_gain";
  for (int64_t p = 0; p < positions; ++p) {
    out << ",loss_pos_" << p;
  }
  out << "\n";
  for (std::size_t i = 0; i < report.validation_history.size(); ++i) {
    const llm::train::ValidationSummary& v = report.validation_history[i];
    out << v.step << "," << csv_number(v.elapsed_seconds) << ","
        << csv_number(v.seconds) << "," << v.batches << "," << v.tokens << ","
        << csv_number(v.loss) << "," << csv_number(v.accuracy) << ","
        << csv_number(v.top5_accuracy) << "," << csv_number(v.top10_accuracy)
        << "," << csv_number(v.mrr) << "," << csv_number(v.mean_rank) << ","
        << csv_number(v.prediction_entropy) << "," << csv_number(v.log_z) << ","
        << csv_number(v.ece) << "," << csv_number(v.brier) << ","
        << csv_number(v.bits_per_byte) << ","
        << csv_number(v.batch_loss_std) << ","
        << csv_number(v.batch_loss_min) << ","
        << csv_number(v.batch_loss_max) << ","
        << csv_number(v.batch_loss_p10) << ","
        << csv_number(v.batch_loss_p50) << ","
        << csv_number(v.batch_loss_p90) << ","
        << csv_number(v.ci95_low) << "," << csv_number(v.ci95_high) << ","
        << csv_number(v.loss_top10_tokens) << ","
        << csv_number(v.loss_top100_tokens) << ","
        << csv_number(v.loss_tail_tokens) << ","
        << csv_number(v.fraction_top10_tokens) << ","
        << csv_number(v.fraction_top100_tokens) << ","
        << csv_number(v.fraction_tail_tokens) << ",";
    for (int q = 0; q < 4; ++q) {
      const float value = q < static_cast<int>(v.loss_by_quarter.size())
                              ? v.loss_by_quarter[static_cast<std::size_t>(q)]
                              : 0.0f;
      out << csv_number(value) << ",";
    }
    const float gain = v.loss_by_quarter.size() == 4
                           ? v.loss_by_quarter[0] - v.loss_by_quarter[3]
                           : 0.0f;
    out << csv_number(gain);
    for (int64_t p = 0; p < positions; ++p) {
      const float value =
          p < static_cast<int64_t>(v.loss_by_position.size())
              ? v.loss_by_position[static_cast<std::size_t>(p)]
              : 0.0f;
      out << "," << csv_number(value);
    }
    out << "\n";
  }
}

const float layer_value(const std::vector<float>& values, int64_t layer) {
  return layer >= 0 && static_cast<std::size_t>(layer) < values.size()
             ? values[static_cast<std::size_t>(layer)]
             : std::numeric_limits<float>::quiet_NaN();
}

void write_layers_csv(const llm::train::TrainReport& report,
                      const llm::nn::ForwardStats& stats,
                      const std::string& path) {
  std::ofstream out(path.c_str());
  LLM_CHECK_MSG(out.good(), "не удалось открыть сводку слоёв: " << path);
  out << "layer,parameter_count,grad_norm,grad_norm_mean,grad_norm_max,"
         "weight_norm,weight_change_ratio,update_ratio,residual_rms,"
         "residual_max_abs,residual_kurtosis,attention_entropy,"
         "attention_entropy_head_min,attention_entropy_head_max,"
         "attention_entropy_head_median,attention_dead_head_fraction,"
         "attention_distance,attention_sink_mass,attention_prev_token_mass,"
         "gate_open_fraction,gate_saturated_fraction,shared_kv_delta_ratio,"
         "linear_state_rms,linear_alpha_mean,linear_beta_mean,"
         "linear_decay_mean,linear_output_gate_fraction\n";
  const int64_t layers = static_cast<int64_t>(report.layers.size());
  for (int64_t layer = 0; layer < layers; ++layer) {
    const llm::train::LayerStats& stat =
        report.layers[static_cast<std::size_t>(layer)];
    out << layer << "," << stat.parameter_count << ","
        << csv_number(stat.grad_norm) << ","
        << csv_number(stat.grad_norm_mean) << ","
        << csv_number(stat.grad_norm_max) << ","
        << csv_number(stat.weight_norm) << ","
        << csv_number(stat.weight_change_ratio) << ","
        << csv_number(stat.update_ratio) << ","
        << csv_number(layer_value(stats.residual_rms, layer)) << ","
        << csv_number(layer_value(stats.residual_max_abs, layer)) << ","
        << csv_number(layer_value(stats.residual_kurtosis, layer)) << ","
        << csv_number(layer_value(stats.attention_entropy, layer)) << ","
        << csv_number(layer_value(stats.attention_entropy_head_min, layer)) << ","
        << csv_number(layer_value(stats.attention_entropy_head_max, layer)) << ","
        << csv_number(layer_value(stats.attention_entropy_head_median, layer)) << ","
        << csv_number(layer_value(stats.attention_dead_head_fraction, layer)) << ","
        << csv_number(layer_value(stats.attention_distance, layer)) << ","
        << csv_number(layer_value(stats.attention_sink_mass, layer)) << ","
        << csv_number(layer_value(stats.attention_prev_token_mass, layer)) << ","
        << csv_number(layer_value(stats.gate_open_fraction, layer)) << ","
        << csv_number(layer_value(stats.gate_saturated_fraction, layer)) << ","
        << csv_number(layer_value(stats.shared_kv_delta_ratio, layer)) << ","
        << csv_number(layer_value(stats.linear_state_rms, layer)) << ","
        << csv_number(layer_value(stats.linear_alpha_mean, layer)) << ","
        << csv_number(layer_value(stats.linear_beta_mean, layer)) << ","
        << csv_number(layer_value(stats.linear_decay_mean, layer)) << ","
        << csv_number(layer_value(stats.linear_output_gate_fraction, layer))
        << "\n";
  }
}

struct ValidationThreshold {
  double steps = -1.0;
  double tokens = -1.0;
  double seconds = -1.0;
};

ValidationThreshold validation_threshold(
    const llm::train::TrainReport& report,
    const llm::train::TrainConfig& train_config, int64_t seq, float threshold) {
  ValidationThreshold result;
  for (std::size_t i = 0; i < report.validation_history.size(); ++i) {
    const llm::train::ValidationSummary& v = report.validation_history[i];
    if (v.loss <= threshold) {
      result.steps = static_cast<double>(v.step);
      result.tokens = static_cast<double>(v.step * train_config.batch_size * seq);
      result.seconds = v.elapsed_seconds;
      return result;
    }
  }
  return result;
}

void write_diagnostics_fields(std::ofstream* out,
                              const llm::nn::ForwardStats& stats,
                              const char* prefix, bool trailing_comma) {
  const std::string p(prefix);
  *out << "    \"" << p << "residual_rms\": ";
  write_float_array(out, stats.residual_rms);
  *out << ",\n    \"" << p << "residual_max_abs\": ";
  write_float_array(out, stats.residual_max_abs);
  *out << ",\n    \"" << p << "residual_kurtosis\": ";
  write_float_array(out, stats.residual_kurtosis);
  *out << ",\n    \"" << p << "attention_entropy\": ";
  write_float_array(out, stats.attention_entropy);
  *out << ",\n    \"" << p << "attention_entropy_head_min\": ";
  write_float_array(out, stats.attention_entropy_head_min);
  *out << ",\n    \"" << p << "attention_entropy_head_max\": ";
  write_float_array(out, stats.attention_entropy_head_max);
  *out << ",\n    \"" << p << "attention_entropy_head_median\": ";
  write_float_array(out, stats.attention_entropy_head_median);
  *out << ",\n    \"" << p << "attention_dead_head_fraction\": ";
  write_float_array(out, stats.attention_dead_head_fraction);
  *out << ",\n    \"" << p << "attention_distance\": ";
  write_float_array(out, stats.attention_distance);
  *out << ",\n    \"" << p << "attention_sink_mass\": ";
  write_float_array(out, stats.attention_sink_mass);
  *out << ",\n    \"" << p << "attention_prev_token_mass\": ";
  write_float_array(out, stats.attention_prev_token_mass);
  *out << ",\n    \"" << p << "gate_open_fraction\": ";
  write_float_array(out, stats.gate_open_fraction);
  *out << ",\n    \"" << p << "gate_saturated_fraction\": ";
  write_float_array(out, stats.gate_saturated_fraction);
  *out << ",\n    \"" << p << "shared_kv_delta_ratio\": ";
  write_float_array(out, stats.shared_kv_delta_ratio);
  *out << ",\n    \"" << p << "linear_state_rms\": ";
  write_float_array(out, stats.linear_state_rms);
  *out << ",\n    \"" << p << "linear_alpha_mean\": ";
  write_float_array(out, stats.linear_alpha_mean);
  *out << ",\n    \"" << p << "linear_beta_mean\": ";
  write_float_array(out, stats.linear_beta_mean);
  *out << ",\n    \"" << p << "linear_decay_mean\": ";
  write_float_array(out, stats.linear_decay_mean);
  *out << ",\n    \"" << p << "linear_output_gate_fraction\": ";
  write_float_array(out, stats.linear_output_gate_fraction);
  *out << ",\n    \"" << p << "loss_by_quarter\": ";
  write_float_array(out, stats.loss_by_quarter);
  *out << ",\n    \"" << p << "context_gain\": ";
  write_json_number(out,
                    stats.loss_by_quarter.size() == 4
                        ? stats.loss_by_quarter[0] - stats.loss_by_quarter[3]
                        : 0.0f);
  *out << (trailing_comma ? ",\n" : "\n");
}

void write_metrics_json(const std::string& path, const std::string& preset,
                        const llm::nn::ModelConfig& config,
                        llm::nn::Model& model,
                        const llm::data::TokenDataset& dataset,
                        const llm::train::TrainConfig& train_config,
                        const llm::train::TrainReport& report,
                        const std::string& checkpoint_path,
                        const RunInfo& run_info,
                        const llm::nn::EmbInitStats* emb_init) {
  const int64_t total = model.parameter_count();
  const int64_t trainable = model.trainable_parameter_count();
  int64_t lookup = 0;
  if (config.embedding_rank > 0) {
    lookup = config.vocab_size * config.embedding_rank +
             config.d_model * config.embedding_rank;
  } else {
    lookup = config.vocab_size * config.d_model *
             (config.tie_embeddings ? 1 : 2);
  }
  if (config.position == llm::nn::PositionKind::kLearned) {
    lookup += config.max_seq_len * config.d_model;
  }
  if (config.ple_dim > 0) {
    lookup += config.vocab_size * (config.n_layers * config.ple_dim);
  }
  if (lookup > total) {
    lookup = total;
  }
  const int64_t dense = total - lookup;

  int64_t kv_per_token = 0;
  int64_t kv_context_windowed = 0;
  // Реальная аллокация KvCache: shared-KV и linear_attention слои не держат
  // собственных буферов, локальные слои — кольцо на sliding_window.
  int64_t kv_alloc_runtime = 0;
  // Прежняя оценка «полный контекст на каждый не-linear слой» — оставлена
  // только для сравнения с историческими metrics.json.
  int64_t kv_alloc_legacy = 0;
  int64_t linear_state_bytes = 0;
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const bool linear = config.has_qwen35_features() &&
                        config.layer_is_linear_attention(layer);
    if (linear) {
      const int64_t conv_hist =
          config.linear_conv_kernel > 0 ? config.linear_conv_kernel - 1 : 0;
      linear_state_bytes += conv_hist * config.linear_conv_dim() * 4;
      linear_state_bytes += config.linear_num_value_heads *
                            config.linear_key_head_dim *
                            config.linear_value_head_dim * 4;
      continue;
    }
    const int64_t layer_head = config.layer_head_dim_at(layer);
    const int64_t kv_bytes_token =
        2 * config.n_kv_heads * layer_head * 4;  // K+V, float32
    kv_alloc_legacy += kv_bytes_token * config.max_seq_len;
    if (config.layer_has_kv(layer)) {
      kv_per_token += kv_bytes_token;
      int64_t length = config.max_seq_len;
      if (config.layer_is_sliding(layer) && config.sliding_window > 0 &&
          config.sliding_window < length) {
        length = config.sliding_window;
      }
      const int64_t bytes = kv_bytes_token * length;
      kv_context_windowed += bytes;
      kv_alloc_runtime += bytes;
    }
  }

  int64_t checkpoint_bytes = 0;
  {
    std::ifstream file(checkpoint_path.c_str(), std::ios::binary);
    if (file.good()) {
      file.seekg(0, std::ios::end);
      checkpoint_bytes = static_cast<int64_t>(file.tellg());
    }
  }

  const int64_t seq_len =
      train_config.seq_len > 0 ? train_config.seq_len : config.max_seq_len;
  const llm::nn::ForwardStats& val_stats = report.final_validation_stats;
  const llm::nn::ForwardStats& train_stats = report.final_train_stats;
  const float steps_to_5 = [&]() -> float {
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      if (report.train_loss[i] <= 5.0f) {
        return static_cast<float>(i + 1);
      }
    }
    return -1.0f;
  }();
  const float steps_to_4 = [&]() -> float {
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      if (report.train_loss[i] <= 4.0f) {
        return static_cast<float>(i + 1);
      }
    }
    return -1.0f;
  }();
  const float steps_to_3 = [&]() -> float {
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      if (report.train_loss[i] <= 3.0f) {
        return static_cast<float>(i + 1);
      }
    }
    return -1.0f;
  }();
  const ValidationThreshold val_to_5 =
      validation_threshold(report, train_config, seq_len, 5.0f);
  const ValidationThreshold val_to_4 =
      validation_threshold(report, train_config, seq_len, 4.0f);
  const ValidationThreshold val_to_3 =
      validation_threshold(report, train_config, seq_len, 3.0f);
  const FlopsBreakdown flops =
      analytic_flops(config, train_config, report, total);

  const llm::train::ValidationSummary* final_validation =
      report.validation_history.empty()
          ? nullptr
          : &report.validation_history.back();

  std::ofstream out(path.c_str());
  LLM_CHECK_MSG(out.good(), "не удалось открыть для записи метрик: " << path);
  out << "{\n";
  out << "  \"preset\": \"" << json_escape(preset) << "\",\n";
  out << "  \"model\": \"" << json_escape(config.to_string()) << "\",\n";
  out << "  \"checkpoint\": \"" << json_escape(checkpoint_path) << "\",\n";
  out << "  \"history_files\": {\n";
  out << "    \"step_history_csv\": \""
      << json_escape(checkpoint_path + ".history.csv") << "\",\n";
  out << "    \"validation_history_csv\": \""
      << json_escape(checkpoint_path + ".validation.csv") << "\",\n";
  out << "    \"layers_csv\": \"" << json_escape(checkpoint_path + ".layers.csv")
      << "\"\n";
  out << "  },\n";
  out << "  \"run_info\": {\n";
  out << "    \"command_line\": \"" << json_escape(run_info.command_line)
      << "\",\n";
  out << "    \"timestamp\": \"" << json_escape(run_info.timestamp) << "\",\n";
  out << "    \"platform\": \"" << json_escape(run_info.platform) << "\",\n";
  out << "    \"compiler\": \"" << json_escape(run_info.compiler) << "\",\n";
  out << "    \"build_flags\": \"" << json_escape(run_info.build_flags)
      << "\",\n";
  out << "    \"cpu_features\": \"" << json_escape(run_info.cpu_features)
      << "\",\n";
  out << "    \"git_commit\": \"" << json_escape(run_info.git_commit) << "\",\n";
  out << "    \"git_dirty\": " << (run_info.git_dirty ? "true" : "false")
      << ",\n";
  out << "    \"threads\": " << run_info.threads << ",\n";
  out << "    \"hardware_threads\": " << run_info.hardware_threads << ",\n";
  out << "    \"env_threads\": " << run_info.env_threads << ",\n";
  out << "    \"corpus_fnv1a64\": \""
      << hex_u64(run_info.corpus_fnv1a64) << "\",\n";
  out << "    \"vocab_fnv1a64\": \"" << hex_u64(run_info.vocab_fnv1a64)
      << "\",\n";
  out << "    \"config_fnv1a64\": \"" << hex_u64(run_info.config_fnv1a64)
      << "\",\n";
  out << "    \"peak_rss_bytes\": " << run_info.peak_rss_bytes << "\n";
  out << "  },\n";
  out << "  \"config\": {\n";
  out << "    \"vocab_size\": " << config.vocab_size << ",\n";
  out << "    \"d_model\": " << config.d_model << ",\n";
  out << "    \"n_layers\": " << config.n_layers << ",\n";
  out << "    \"n_heads\": " << config.n_heads << ",\n";
  out << "    \"n_kv_heads\": " << config.n_kv_heads << ",\n";
  out << "    \"head_dim\": " << config.head_dim() << ",\n";
  out << "    \"ffn_hidden\": " << config.ffn_hidden << ",\n";
  out << "    \"max_seq_len\": " << config.max_seq_len << ",\n";
  out << "    \"rope_theta\": " << config.rope_theta << ",\n";
  out << "    \"norm_eps\": " << config.norm_eps << ",\n";
  out << "    \"norm\": \"" << norm_name(config.norm) << "\",\n";
  out << "    \"ffn_kind\": \"" << ffn_name(config.ffn) << "\",\n";
  out << "    \"tie_embeddings\": " << (config.tie_embeddings ? "true" : "false")
      << ",\n";
  out << "    \"qk_norm\": " << (config.qk_norm ? "true" : "false") << ",\n";
  out << "    \"v_norm\": " << (config.v_norm ? "true" : "false") << ",\n";
  out << "    \"layer_output_scale\": "
      << (config.layer_output_scale ? "true" : "false") << ",\n";
  out << "    \"attention_bias\": "
      << (config.attention_bias ? "true" : "false") << ",\n";
  out << "    \"mlp_bias\": " << (config.mlp_bias ? "true" : "false") << ",\n";
  out << "    \"sandwich_norm\": "
      << (config.sandwich_norm ? "true" : "false") << ",\n";
  out << "    \"post_norm\": " << (config.post_norm ? "true" : "false")
      << ",\n";
  out << "    \"scale_embeddings\": "
      << (config.scale_embeddings ? "true" : "false") << ",\n";
  out << "    \"attn_logit_softcapping\": " << config.attn_logit_softcapping
      << ",\n";
  out << "    \"final_logit_softcapping\": " << config.final_logit_softcapping
      << ",\n";
  out << "    \"sliding_window\": " << config.sliding_window << ",\n";
  out << "    \"sliding_window_pattern\": " << config.sliding_window_pattern
      << ",\n";
  out << "    \"layer_is_sliding\": [";
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    if (layer != 0) out << ", ";
    out << (config.layer_is_sliding(layer) ? "true" : "false");
  }
  out << "],\n";
  out << "    \"shared_kv_layers\": " << config.shared_kv_layers << ",\n";
  out << "    \"shared_kv_rank\": " << config.shared_kv_rank << ",\n";
  out << "    \"ple_dim\": " << config.ple_dim << ",\n";
  out << "    \"rope_local_theta\": " << config.rope_local_theta << ",\n";
  out << "    \"partial_rope_dim\": " << config.partial_rope_dim << ",\n";
  out << "    \"attn_output_gate\": "
      << (config.attn_output_gate ? "true" : "false") << ",\n";
  out << "    \"has_qwen35_features\": "
      << (config.has_qwen35_features() ? "true" : "false") << "\n";
  out << "  },\n";
  out << "  \"params\": {\n";
  out << "    \"total\": " << total << ",\n";
  out << "    \"trainable\": " << trainable << ",\n";
  out << "    \"lookup_embedding\": " << lookup << ",\n";
  out << "    \"dense_non_lookup\": " << dense << ",\n";
  out << "    \"weights_mb\": " << (4.0 * total / 1e6) << ",\n";
  out << "    \"optimizer_state_mb_est\": " << (8.0 * trainable / 1e6)
      << ",\n";
  out << "    \"checkpoint_bytes\": " << checkpoint_bytes << "\n";
  out << "  },\n";
  out << "  \"parameter_groups\": [\n";
  for (std::size_t g = 0; g < report.groups.size(); ++g) {
    const llm::train::GroupStats& s = report.groups[g];
    out << "    {\"name\": \"" << json_escape(s.name)
        << "\", \"parameter_count\": " << s.parameter_count
        << ", \"grad_norm\": ";
    write_json_number(&out, s.grad_norm);
    out << ", \"grad_norm_mean\": ";
    write_json_number(&out, s.grad_norm_mean);
    out << ", \"grad_norm_max\": ";
    write_json_number(&out, s.grad_norm_max);
    out << ", \"weight_norm\": ";
    write_json_number(&out, s.weight_norm);
    out << ", \"weight_change_ratio\": ";
    write_json_number(&out, s.weight_change_ratio);
    out << ", \"update_ratio\": ";
    write_json_number(&out, s.update_ratio);
    out << "}" << (g + 1 < report.groups.size() ? "," : "") << "\n";
  }
  out << "  ],\n";
  out << "  \"layers\": [\n";
  for (std::size_t l = 0; l < report.layers.size(); ++l) {
    const llm::train::LayerStats& s = report.layers[l];
    const int64_t layer = s.layer;
    out << "    {\"layer\": " << layer
        << ", \"parameter_count\": " << s.parameter_count
        << ", \"grad_norm\": ";
    write_json_number(&out, s.grad_norm);
    out << ", \"grad_norm_mean\": ";
    write_json_number(&out, s.grad_norm_mean);
    out << ", \"grad_norm_max\": ";
    write_json_number(&out, s.grad_norm_max);
    out << ", \"weight_norm\": ";
    write_json_number(&out, s.weight_norm);
    out << ", \"weight_change_ratio\": ";
    write_json_number(&out, s.weight_change_ratio);
    out << ", \"update_ratio\": ";
    write_json_number(&out, s.update_ratio);
    const llm::nn::ForwardStats& diag_stats =
        report.has_validation_stats ? val_stats : train_stats;
    out << ", \"residual_rms\": ";
    write_json_number(&out, layer_value(diag_stats.residual_rms, layer));
    out << ", \"residual_max_abs\": ";
    write_json_number(&out, layer_value(diag_stats.residual_max_abs, layer));
    out << ", \"residual_kurtosis\": ";
    write_json_number(&out, layer_value(diag_stats.residual_kurtosis, layer));
    out << ", \"attention_entropy\": ";
    write_json_number(&out, layer_value(diag_stats.attention_entropy, layer));
    out << ", \"attention_distance\": ";
    write_json_number(&out, layer_value(diag_stats.attention_distance, layer));
    out << ", \"attention_sink_mass\": ";
    write_json_number(&out, layer_value(diag_stats.attention_sink_mass, layer));
    out << ", \"attention_prev_token_mass\": ";
    write_json_number(&out,
                      layer_value(diag_stats.attention_prev_token_mass, layer));
    out << ", \"gate_open_fraction\": ";
    write_json_number(&out, layer_value(diag_stats.gate_open_fraction, layer));
    out << ", \"gate_saturated_fraction\": ";
    write_json_number(&out,
                      layer_value(diag_stats.gate_saturated_fraction, layer));
    out << ", \"shared_kv_delta_ratio\": ";
    write_json_number(&out,
                      layer_value(diag_stats.shared_kv_delta_ratio, layer));
    out << ", \"linear_state_rms\": ";
    write_json_number(&out, layer_value(diag_stats.linear_state_rms, layer));
    out << ", \"linear_alpha_mean\": ";
    write_json_number(&out, layer_value(diag_stats.linear_alpha_mean, layer));
    out << ", \"linear_beta_mean\": ";
    write_json_number(&out, layer_value(diag_stats.linear_beta_mean, layer));
    out << ", \"linear_decay_mean\": ";
    write_json_number(&out, layer_value(diag_stats.linear_decay_mean, layer));
    out << ", \"linear_output_gate_fraction\": ";
    write_json_number(&out,
                      layer_value(diag_stats.linear_output_gate_fraction, layer));
    out << "}" << (l + 1 < report.layers.size() ? "," : "") << "\n";
  }
  out << "  ],\n";
  out << "  \"memory_architecture\": {\n";
  out << "    \"kv_bytes_per_token\": " << kv_per_token << ",\n";
  out << "    \"kv_bytes_max_context_windowed\": " << kv_context_windowed
      << ",\n";
  out << "    \"kv_bytes_runtime_alloc\": " << kv_alloc_runtime << ",\n";
  out << "    \"kv_bytes_full_alloc_current\": " << kv_alloc_runtime << ",\n";
  out << "    \"kv_bytes_naive_full_alloc_legacy\": " << kv_alloc_legacy
      << ",\n";
  out << "    \"linear_state_bytes_batch1\": " << linear_state_bytes << ",\n";
  out << "    \"weights_mb\": " << (4.0 * total / 1e6) << ",\n";
  out << "    \"optimizer_state_mb_est\": " << (8.0 * trainable / 1e6) << ",\n";
  out << "    \"checkpoint_bytes\": " << checkpoint_bytes << ",\n";
  out << "    \"peak_rss_bytes\": " << run_info.peak_rss_bytes << "\n";
  out << "  },\n";
  out << "  \"training\": {\n";
  out << "    \"steps\": " << train_config.steps << ",\n";
  out << "    \"steps_run\": " << report.train_loss.size() << ",\n";
  out << "    \"resumed_from\": " << report.resumed_from << ",\n";
  out << "    \"batch_size\": " << train_config.batch_size << ",\n";
  out << "    \"seq_len\": " << seq_len << ",\n";
  out << "    \"seed\": " << train_config.seed << ",\n";
  out << "    \"dropout\": " << config.dropout << ",\n";
  out << "    \"max_learning_rate\": " << train_config.max_learning_rate << ",\n";
  out << "    \"warmup_steps\": " << train_config.warmup_steps << ",\n";
  out << "    \"weight_decay\": " << train_config.weight_decay << ",\n";
  out << "    \"grad_clip\": " << train_config.grad_clip << ",\n";
  out << "    \"eval_batches\": " << train_config.eval_batches << ",\n";
  out << "    \"diagnostics_every\": " << train_config.diagnostics_every << ",\n";
  out << "    \"train_tokens_available\": " << dataset.train_size() << ",\n";
  out << "    \"validation_tokens_available\": " << dataset.validation_size()
      << ",\n";
  out << "    \"validation_tokens_evaluated\": "
      << (final_validation != nullptr ? final_validation->tokens : 0) << "\n";
  out << "  },\n";
  out << "  \"runtime\": {\n";
  out << "    \"seconds\": ";
  write_json_number(&out, report.seconds);
  out << ",\n    \"tokens_processed\": " << report.tokens_processed << ",\n";
  out << "    \"steps_per_second\": ";
  write_json_number(&out, report.steps_per_second);
  out << ",\n    \"tokens_per_second\": ";
  write_json_number(&out, report.tokens_per_second);
  out << ",\n    \"approx_total_gflops\": ";
  write_json_number(&out, report.approx_total_gflops);
  out << ",\n    \"approx_avg_gflops\": ";
  write_json_number(
      &out, report.seconds > 0.0 ? report.approx_total_gflops / report.seconds
                                 : 0.0);
  out << ",\n    \"forward_seconds_total\": ";
  write_json_number(&out, report.forward_seconds_total);
  out << ",\n    \"backward_seconds_total\": ";
  write_json_number(&out, report.backward_seconds_total);
  out << ",\n    \"optimizer_seconds_total\": ";
  write_json_number(&out, report.optimizer_seconds_total);
  out << ",\n    \"validation_seconds_total\": ";
  write_json_number(&out, report.validation_seconds_total);
  out << ",\n    \"checkpoint_seconds_total\": ";
  write_json_number(&out, report.checkpoint_seconds_total);
  out << ",\n    \"other_seconds_total\": ";
  write_json_number(&out, report.other_seconds_total);
  out << ",\n    \"step_time_mean\": ";
  write_json_number(&out, report.step_time_mean);
  out << ",\n    \"step_time_p50\": ";
  write_json_number(&out, report.step_time_p50);
  out << ",\n    \"step_time_p95\": ";
  write_json_number(&out, report.step_time_p95);
  out << ",\n    \"step_time_max\": ";
  write_json_number(&out, report.step_time_max);
  out << ",\n    \"validation_time_mean\": ";
  write_json_number(&out, report.validation_time_mean);
  out << ",\n    \"validation_time_p95\": ";
  write_json_number(&out, report.validation_time_p95);
  out << ",\n    \"peak_rss_bytes\": " << run_info.peak_rss_bytes << ",\n";
  out << "    \"flops_linear_train\": ";
  write_json_number(&out, flops.linear_train);
  out << ",\n    \"flops_attention_core_train\": ";
  write_json_number(&out, flops.attention_core_train);
  out << ",\n    \"flops_linear_attention_train_est\": ";
  write_json_number(&out, flops.linear_attention_train);
  out << ",\n    \"flops_analytic_total_train\": ";
  write_json_number(&out, flops.total_train);
  out << ",\n    \"flops_analytic_avg_gflops\": ";
  write_json_number(&out, report.seconds > 0.0
                               ? flops.total_train / 1e9 / report.seconds
                               : 0.0);
  out << "\n  },\n";
  out << "  \"loss\": {\n";
  out << "    \"train_first\": ";
  write_json_number(&out, report.train_loss_first);
  out << ",\n    \"train_final\": ";
  write_json_number(&out, report.final_train_loss);
  out << ",\n    \"train_best\": ";
  write_json_number(&out, report.train_loss_best);
  out << ",\n    \"train_best_step\": " << report.train_loss_best_step << ",\n";
  out << "    \"train_final_perplexity\": ";
  write_json_number(&out, std::exp(report.final_train_loss));
  out << ",\n    \"train_std\": ";
  write_json_number(&out, report.train_loss_std);
  out << ",\n    \"train_min\": ";
  write_json_number(&out, report.train_loss_min);
  out << ",\n    \"train_max\": ";
  write_json_number(&out, report.train_loss_max);
  out << ",\n    \"train_median\": ";
  write_json_number(&out, report.train_loss_median);
  out << ",\n    \"train_mad\": ";
  write_json_number(&out, report.train_loss_mad);
  out << ",\n    \"loss_spike_count\": " << report.loss_spike_count << ",\n";
  out << "    \"loss_spike_max\": ";
  write_json_number(&out, report.loss_spike_max);
  out << ",\n    \"loss_spike_recovery_steps_mean\": ";
  write_json_number(&out, report.loss_spike_recovery_steps_mean);
  out << ",\n    \"validation_final\": ";
  write_json_number(&out, report.final_validation_loss);
  out << ",\n    \"validation_final_perplexity\": ";
  write_json_number(&out, std::exp(report.final_validation_loss));
  out << ",\n    \"validation_best\": ";
  write_json_number(&out, report.best_validation_loss);
  out << ",\n    \"validation_best_step\": " << report.best_step << ",\n";
  out << "    \"validation_best_perplexity\": ";
  write_json_number(&out, std::exp(report.best_validation_loss));
  out << ",\n    \"overfit_gap_final\": ";
  write_json_number(&out,
                    report.final_validation_loss - report.final_train_loss);
  out << ",\n    \"steps_to_train_loss_5\": ";
  write_json_number(&out, steps_to_5);
  out << ",\n    \"steps_to_train_loss_4\": ";
  write_json_number(&out, steps_to_4);
  out << ",\n    \"steps_to_train_loss_3\": ";
  write_json_number(&out, steps_to_3);
  out << ",\n    \"steps_to_validation_loss_5\": ";
  write_json_number(&out, val_to_5.steps);
  out << ",\n    \"steps_to_validation_loss_4\": ";
  write_json_number(&out, val_to_4.steps);
  out << ",\n    \"steps_to_validation_loss_3\": ";
  write_json_number(&out, val_to_3.steps);
  out << ",\n    \"tokens_to_validation_loss_5\": ";
  write_json_number(&out, val_to_5.tokens);
  out << ",\n    \"tokens_to_validation_loss_4\": ";
  write_json_number(&out, val_to_4.tokens);
  out << ",\n    \"tokens_to_validation_loss_3\": ";
  write_json_number(&out, val_to_3.tokens);
  out << ",\n    \"seconds_to_validation_loss_5\": ";
  write_json_number(&out, val_to_5.seconds);
  out << ",\n    \"seconds_to_validation_loss_4\": ";
  write_json_number(&out, val_to_4.seconds);
  out << ",\n    \"seconds_to_validation_loss_3\": ";
  write_json_number(&out, val_to_3.seconds);
  out << "\n  },\n";
  out << "  \"quality\": {\n";
  out << "    \"final_train_accuracy\": ";
  write_json_number(&out, report.final_train_accuracy);
  out << ",\n    \"final_validation_accuracy\": ";
  write_json_number(&out, report.final_validation_accuracy);
  out << ",\n    \"final_train_prediction_entropy\": ";
  write_json_number(&out, report.final_train_prediction_entropy);
  out << ",\n    \"final_validation_prediction_entropy\": ";
  write_json_number(&out, report.final_validation_prediction_entropy);
  out << ",\n    \"final_train_log_z\": ";
  write_json_number(&out, report.final_train_log_z);
  out << ",\n    \"final_validation_log_z\": ";
  write_json_number(&out, report.final_validation_log_z);
  if (final_validation != nullptr) {
    const llm::train::ValidationSummary& v = *final_validation;
    out << ",\n    \"validation_top5_accuracy\": ";
    write_json_number(&out, v.top5_accuracy);
    out << ",\n    \"validation_top10_accuracy\": ";
    write_json_number(&out, v.top10_accuracy);
    out << ",\n    \"validation_mrr\": ";
    write_json_number(&out, v.mrr);
    out << ",\n    \"validation_mean_rank\": ";
    write_json_number(&out, v.mean_rank);
    out << ",\n    \"validation_ece\": ";
    write_json_number(&out, v.ece);
    out << ",\n    \"validation_brier\": ";
    write_json_number(&out, v.brier);
    out << ",\n    \"validation_bits_per_byte\": ";
    write_json_number(&out, v.bits_per_byte);
    out << ",\n    \"validation_batch_loss_std\": ";
    write_json_number(&out, v.batch_loss_std);
    out << ",\n    \"validation_batch_loss_min\": ";
    write_json_number(&out, v.batch_loss_min);
    out << ",\n    \"validation_batch_loss_max\": ";
    write_json_number(&out, v.batch_loss_max);
    out << ",\n    \"validation_batch_loss_p10\": ";
    write_json_number(&out, v.batch_loss_p10);
    out << ",\n    \"validation_batch_loss_p50\": ";
    write_json_number(&out, v.batch_loss_p50);
    out << ",\n    \"validation_batch_loss_p90\": ";
    write_json_number(&out, v.batch_loss_p90);
    out << ",\n    \"validation_ci95_low\": ";
    write_json_number(&out, v.ci95_low);
    out << ",\n    \"validation_ci95_high\": ";
    write_json_number(&out, v.ci95_high);
    out << ",\n    \"validation_loss_top10_tokens\": ";
    write_json_number(&out, v.loss_top10_tokens);
    out << ",\n    \"validation_loss_top100_tokens\": ";
    write_json_number(&out, v.loss_top100_tokens);
    out << ",\n    \"validation_loss_tail_tokens\": ";
    write_json_number(&out, v.loss_tail_tokens);
    out << ",\n    \"validation_fraction_top10_tokens\": ";
    write_json_number(&out, v.fraction_top10_tokens);
    out << ",\n    \"validation_fraction_top100_tokens\": ";
    write_json_number(&out, v.fraction_top100_tokens);
    out << ",\n    \"validation_fraction_tail_tokens\": ";
    write_json_number(&out, v.fraction_tail_tokens);
    out << ",\n    \"validation_loss_by_position\": ";
    write_float_array(&out, v.loss_by_position);
    out << ",\n    \"validation_batch_losses\": ";
    write_float_array(&out, v.batch_losses);
    out << "\n";
  } else {
    out << "\n";
  }
  out << "  },\n";
  out << "  \"dynamics\": {\n";
  out << "    \"grad_norm_mean\": ";
  write_json_number(&out, report.grad_norm_mean);
  out << ",\n    \"grad_norm_max\": ";
  write_json_number(&out, report.grad_norm_max);
  out << ",\n    \"grad_norm_final\": ";
  write_json_number(&out, report.grad_norm_final);
  out << ",\n    \"grad_norm_p50\": ";
  write_json_number(&out, report.grad_norm_p50);
  out << ",\n    \"grad_norm_p90\": ";
  write_json_number(&out, report.grad_norm_p90);
  out << ",\n    \"grad_norm_p99\": ";
  write_json_number(&out, report.grad_norm_p99);
  out << ",\n    \"grad_norm_std\": ";
  write_json_number(&out, report.grad_norm_std);
  out << ",\n    \"grad_clip_events\": " << report.grad_clip_events << ",\n";
  out << "    \"grad_clipped_fraction\": ";
  write_json_number(&out, report.train_loss.empty()
                               ? 0.0
                               : static_cast<double>(report.grad_clip_events) /
                                     static_cast<double>(report.train_loss.size()));
  out << ",\n    \"grad_cosine_mean\": ";
  write_json_number(&out, report.grad_cosine_mean);
  out << ",\n    \"grad_cosine_final\": ";
  write_json_number(&out, report.grad_cosine_final);
  out << ",\n    \"update_ratio_mean\": ";
  write_json_number(&out, report.update_ratio_mean);
  out << ",\n    \"update_ratio_max\": ";
  write_json_number(&out, report.update_ratio_max);
  out << ",\n    \"update_ratio_final\": ";
  write_json_number(&out, report.update_ratio_final);
  out << ",\n    \"update_ratio_p50\": ";
  write_json_number(&out, report.update_ratio_p50);
  out << ",\n    \"update_ratio_p90\": ";
  write_json_number(&out, report.update_ratio_p90);
  out << ",\n    \"update_ratio_p99\": ";
  write_json_number(&out, report.update_ratio_p99);
  out << ",\n";
  write_diagnostics_fields(&out, train_stats, "train_", true);
  write_diagnostics_fields(&out, val_stats, "validation_", false);
  out << "  },\n";
  if (report.ema_enabled) {
    out << "  \"ema\": {\n";
    out << "    \"enabled\": true,\n";
    out << "    \"beta\": ";
    write_json_number(&out, report.ema_beta);
    out << ",\n    \"start\": " << report.ema_start << ",\n";
    out << "    \"updates\": " << report.ema_updates << ",\n";
    out << "    \"parameter_count\": " << report.ema_parameter_count
        << ",\n";
    out << "    \"distance_l2\": ";
    write_json_number(&out, report.ema_distance_l2);
    out << ",\n    \"distance_rms\": ";
    write_json_number(&out, report.ema_distance_rms);
    out << ",\n    \"distance_rel\": ";
    write_json_number(&out, report.ema_distance_rel);
    out << ",\n    \"theta_norm\": ";
    write_json_number(&out, report.ema_theta_norm);
    out << ",\n    \"weight_norm\": ";
    write_json_number(&out, report.ema_weight_norm);
    out << ",\n    \"val_loss_theta\": ";
    write_json_number(&out, report.ema_val_loss_theta);
    out << ",\n    \"val_loss_ema\": ";
    write_json_number(&out, report.ema_val_loss_ema);
    out << ",\n    \"val_gain\": ";
    write_json_number(&out,
                      report.ema_val_loss_theta - report.ema_val_loss_ema);
    out << "\n  },\n";
  }
  if (report.jepa_enabled) {
    out << "  \"jepa\": {\n";
    out << "    \"enabled\": true,\n";
    out << "    \"lambda\": ";
    write_json_number(&out, report.jepa_lambda);
    out << ",\n    \"k\": " << report.jepa_k << ",\n";
    out << "    \"dim\": " << report.jepa_dim << ",\n";
    out << "    \"vicreg\": ";
    write_json_number(&out, report.jepa_vicreg);
    out << ",\n    \"ema_beta\": ";
    write_json_number(&out, report.jepa_ema_beta);
    out << ",\n    \"start\": " << report.jepa_start << ",\n";
    out << "    \"steps\": " << report.jepa_steps << ",\n";
    out << "    \"predictor_parameters\": "
        << report.jepa_predictor_parameters << ",\n";
    out << "    \"loss_mean\": ";
    write_json_number(&out, report.jepa_loss_mean);
    out << ",\n    \"loss_final\": ";
    write_json_number(&out, report.jepa_loss_final);
    out << ",\n    \"invariance_mean\": ";
    write_json_number(&out, report.jepa_inv_mean);
    out << ",\n    \"invariance_final\": ";
    write_json_number(&out, report.jepa_inv_final);
    out << ",\n    \"variance_mean\": ";
    write_json_number(&out, report.jepa_var_mean);
    out << ",\n    \"variance_final\": ";
    write_json_number(&out, report.jepa_var_final);
    out << ",\n    \"covariance_mean\": ";
    write_json_number(&out, report.jepa_cov_mean);
    out << ",\n    \"covariance_final\": ";
    write_json_number(&out, report.jepa_cov_final);
    out << ",\n    \"target\": " << report.jepa_target;
    out << ",\n    \"lr_mult\": ";
    write_json_number(&out, report.jepa_lr_mult);
    out << ",\n    \"loss_kind\": " << report.jepa_loss_kind;
    out << ",\n    \"vicreg_mode\": " << report.jepa_vicreg_mode;
    out << ",\n    \"pretrain_steps\": " << report.jepa_pretrain_steps;
    out << ",\n    \"lambda_ramp\": " << report.jepa_lambda_ramp;
    out << ",\n    \"stop\": " << report.jepa_stop;
    out << ",\n    \"view\": " << report.jepa_view;
    out << ",\n    \"view_target\": " << report.jepa_view_target;
    out << ",\n    \"temperature\": ";
    write_json_number(&out, report.jepa_temperature);
    out << ",\n    \"lambda_eff_mean\": ";
    write_json_number(&out, report.jepa_lambda_eff_mean);
    out << ",\n    \"p_norm_mean\": ";
    write_json_number(&out, report.jepa_p_norm_mean);
    out << ",\n    \"p_norm_final\": ";
    write_json_number(&out, report.jepa_p_norm_final);
    out << ",\n    \"z_norm_mean\": ";
    write_json_number(&out, report.jepa_z_norm_mean);
    out << ",\n    \"z_norm_final\": ";
    write_json_number(&out, report.jepa_z_norm_final);
    out << ",\n    \"predictor_grad_norm_mean\": ";
    write_json_number(&out, report.jepa_pred_grad_norm_mean);
    out << ",\n    \"predictor_grad_norm_final\": ";
    write_json_number(&out, report.jepa_pred_grad_norm_final);
    out << "\n  },\n";
  }
  out << "  \"validation_history\": [\n";
  for (std::size_t i = 0; i < report.validation_history.size(); ++i) {
    const llm::train::ValidationSummary& v = report.validation_history[i];
    out << "    {\"step\": " << v.step << ", \"elapsed_seconds\": ";
    write_json_number(&out, v.elapsed_seconds);
    out << ", \"seconds\": ";
    write_json_number(&out, v.seconds);
    out << ", \"batches\": " << v.batches << ", \"tokens\": " << v.tokens
        << ", \"loss\": ";
    write_json_number(&out, v.loss);
    out << ", \"accuracy\": ";
    write_json_number(&out, v.accuracy);
    out << ", \"top5_accuracy\": ";
    write_json_number(&out, v.top5_accuracy);
    out << ", \"top10_accuracy\": ";
    write_json_number(&out, v.top10_accuracy);
    out << ", \"mrr\": ";
    write_json_number(&out, v.mrr);
    out << ", \"mean_rank\": ";
    write_json_number(&out, v.mean_rank);
    out << ", \"prediction_entropy\": ";
    write_json_number(&out, v.prediction_entropy);
    out << ", \"log_z\": ";
    write_json_number(&out, v.log_z);
    out << ", \"ece\": ";
    write_json_number(&out, v.ece);
    out << ", \"brier\": ";
    write_json_number(&out, v.brier);
    out << ", \"bits_per_byte\": ";
    write_json_number(&out, v.bits_per_byte);
    out << ", \"batch_loss_std\": ";
    write_json_number(&out, v.batch_loss_std);
    out << ", \"ci95_low\": ";
    write_json_number(&out, v.ci95_low);
    out << ", \"ci95_high\": ";
    write_json_number(&out, v.ci95_high);
    out << ", \"loss_top10_tokens\": ";
    write_json_number(&out, v.loss_top10_tokens);
    out << ", \"loss_top100_tokens\": ";
    write_json_number(&out, v.loss_top100_tokens);
    out << ", \"loss_tail_tokens\": ";
    write_json_number(&out, v.loss_tail_tokens);
    out << ", \"loss_by_quarter\": ";
    write_float_array(&out, v.loss_by_quarter);
    out << "}" << (i + 1 < report.validation_history.size() ? "," : "") << "\n";
  }
  out << "  ]";
  if (emb_init != nullptr && !emb_init->path.empty()) {
    out << ",\n";
    out << "  \"emb_init\": {\n";
    out << "    \"enabled\": true,\n";
    out << "    \"path\": \"" << json_escape(emb_init->path) << "\",\n";
    out << "    \"format\": \"float32_le_rowmajor\",\n";
    out << "    \"vocab_size\": " << emb_init->vocab_size << ",\n";
    out << "    \"dim\": " << emb_init->dim << ",\n";
    out << "    \"zero_rows\": " << emb_init->zero_rows << ",\n";
    out << "    \"rms\": ";
    write_json_number(&out, emb_init->rms);
    out << ",\n    \"rms_file\": ";
    write_json_number(&out, emb_init->rms_file);
    out << ",\n    \"blend\": ";
    write_json_number(&out, emb_init->blend);
    out << ",\n    \"rms_seed\": ";
    write_json_number(&out, emb_init->rms_seed);
    out << ",\n    \"mean_row_norm\": ";
    write_json_number(&out, emb_init->mean_row_norm);
    out << ",\n    \"min_row_norm\": ";
    write_json_number(&out, emb_init->min_row_norm);
    out << ",\n    \"max_row_norm\": ";
    write_json_number(&out, emb_init->max_row_norm);
    out << ",\n    \"cosine_with_seed\": ";
    write_json_number(&out, emb_init->cosine_with_seed);
    out << ",\n    \"finite\": " << (emb_init->finite ? "true" : "false")
        << "\n";
    out << "  }\n";
  } else {
    out << "\n";
  }
  out << "}\n";
  out.close();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "использование: %s <корпус.txt> <словарь.bpe> [пресет "
                 "(ablation|nano|tiny|small|gemma1|gemma2|gemma3|gemma4|"
                 "qwen3|qwen35|qwen2|tessera|tessera_long|tessera_hybrid|"
                 "tessera_shared|tessera_wide|tessera_wide_hd64) "
                 "или пресет:key=value,...] "
                 "[шагов] [батч] [дропаут] [зерно] [выход.llmw]\n",
                 argv[0]);
    return 1;
  }
  const std::string corpus_path = argv[1];
  const std::string vocab_path = argv[2];
  const std::string preset = argc > 3 ? argv[3] : "nano";
  const int64_t steps = argc > 4 ? std::atoll(argv[4]) : 2000;
  const int64_t batch = argc > 5 ? std::atoll(argv[5]) : 16;
  const float dropout =
      argc > 6 ? static_cast<float>(std::atof(argv[6])) : 0.0f;
  const uint64_t seed =
      argc > 7 ? static_cast<uint64_t>(std::atoll(argv[7])) : 1234;
  const std::string output = argc > 8 ? argv[8] : std::string();

  const llm::Bpe tokenizer = llm::Bpe::load(vocab_path);
  llm::nn::ModelConfig config = llm::nn::ModelConfig::by_name(preset);

  // Словарь модели обязан совпадать со словарём токенизатора. Берём его из
  // файла: расхождение здесь проявилось бы не ошибкой, а бессмысленным
  // обучением.
  config.vocab_size = tokenizer.vocab_size();
  config.dropout = dropout;
  config.validate();

  std::printf("модель: %s\n", config.to_string().c_str());

  const std::string text = bench::read_file(corpus_path);
  const llm::data::TokenDataset dataset =
      llm::data::TokenDataset::from_text(text, tokenizer, 0.1);

  llm::nn::Model model(config, seed);

  // 70_spectral_ppmi_init: внешняя инициализация token-эмбеддинга.
  // При непустом LLM_EMB_INIT заменяется token_embedding_ (и lm_head_ при
  // tie_embeddings=false); остальные параметры остаются от seed. Без env
  // поведение бит-в-бит baseline.
  llm::nn::EmbInitStats emb_init;
  bool emb_init_enabled = false;
  const char* env_emb_init = std::getenv("LLM_EMB_INIT");
  if (env_emb_init != nullptr && *env_emb_init != '\0') {
    llm::nn::apply_emb_init_from_file(&model, env_emb_init, &emb_init);
    emb_init_enabled = true;
    std::printf(
        "инициализация эмбеддинга: path=%s blend=%.3f rms=%.6f "
        "(file %.6f, seed %.6f) cosine_seed=%.6f row_norm=%.6f "
        "[%.6f; %.6f] zero_rows=%lld\n",
        emb_init.path.c_str(), emb_init.blend, emb_init.rms,
        emb_init.rms_file, emb_init.rms_seed, emb_init.cosine_with_seed,
        emb_init.mean_row_norm, emb_init.min_row_norm, emb_init.max_row_norm,
        static_cast<long long>(emb_init.zero_rows));
  }

  llm::train::TrainConfig train_config;
  train_config.steps = steps;
  train_config.batch_size = batch;
  train_config.warmup_steps = steps / 20 + 1;
  train_config.checkpoint_every = steps / 4 > 0 ? steps / 4 : steps;
  train_config.seed = seed;
  // Протокольные overrides для отдельных проверок устойчивости: значения
  // попадают в metrics.json (training.*), а CLI остаётся прежним.
  const auto env_float = [](const char* name, float* out) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') {
      return;
    }
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    LLM_CHECK_MSG(end != text && *end == '\0' && std::isfinite(value),
                  "некорректное значение " << name << "='" << text << "'");
    *out = static_cast<float>(value);
  };
  const auto env_int = [](const char* name, int64_t* out) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') {
      return;
    }
    char* end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    LLM_CHECK_MSG(end != text && *end == '\0',
                  "некорректное значение " << name << "='" << text << "'");
    *out = static_cast<int64_t>(value);
  };
  env_float("LLM_GRAD_CLIP", &train_config.grad_clip);
  env_float("LLM_LR", &train_config.max_learning_rate);
  env_float("LLM_MIN_LR_RATIO", &train_config.min_lr_ratio);
  env_float("LLM_WEIGHT_DECAY", &train_config.weight_decay);
  env_int("LLM_EVAL_BATCHES", &train_config.eval_batches);
  env_int("LLM_WARMUP_STEPS", &train_config.warmup_steps);
  int64_t ema_flag = 0;
  env_int("LLM_EMA", &ema_flag);
  train_config.ema = ema_flag != 0;
  env_float("LLM_EMA_BETA", &train_config.ema_beta);
  env_int("LLM_EMA_START", &train_config.ema_start);
  env_float("LLM_SELF_DISTILL", &train_config.self_distill_weight);
  // 120_jepa: env-gated JEPA aux-loss (по умолчанию выключен).
  int64_t jepa_flag = 0;
  env_int("LLM_JEPA", &jepa_flag);
  train_config.jepa = jepa_flag != 0;
  env_float("LLM_JEPA_LAMBDA", &train_config.jepa_lambda);
  env_int("LLM_JEPA_K", &train_config.jepa_k);
  env_int("LLM_JEPA_DIM", &train_config.jepa_dim);
  env_float("LLM_JEPA_VICREG", &train_config.jepa_vicreg);
  env_float("LLM_JEPA_EMA_BETA", &train_config.jepa_ema_beta);
  env_int("LLM_JEPA_START", &train_config.jepa_start);
  env_int("LLM_JEPA_TARGET", &train_config.jepa_target);
  env_float("LLM_JEPA_LR_MULT", &train_config.jepa_lr_mult);
  env_int("LLM_JEPA_LOSS", &train_config.jepa_loss_kind);
  env_int("LLM_JEPA_VICREG_MODE", &train_config.jepa_vicreg_mode);
  env_int("LLM_JEPA_MASK_BLOCKS", &train_config.jepa_mask_blocks);
  env_int("LLM_JEPA_MASK_LEN", &train_config.jepa_mask_len);
  env_int("LLM_JEPA_MASK_ID", &train_config.jepa_mask_id);
  env_int("LLM_JEPA_PRETRAIN_STEPS", &train_config.jepa_pretrain_steps);
  // 122_jepa_v3: расписание lambda и masked-view aux (env-gated, default off).
  env_int("LLM_JEPA_LAMBDA_RAMP", &train_config.jepa_lambda_ramp);
  env_int("LLM_JEPA_STOP", &train_config.jepa_stop);
  env_int("LLM_JEPA_VIEW", &train_config.jepa_view);
  env_float("LLM_JEPA_TEMPERATURE", &train_config.jepa_temperature);
  const char* jepa_view_target_env = std::getenv("LLM_JEPA_VIEW_TARGET");
  if (jepa_view_target_env != nullptr && *jepa_view_target_env != '\0') {
    const std::string jepa_view_target_value(jepa_view_target_env);
    if (jepa_view_target_value == "ema" || jepa_view_target_value == "0") {
      train_config.jepa_view_target = 0;
    } else if (jepa_view_target_value == "self" ||
               jepa_view_target_value == "1") {
      train_config.jepa_view_target = 1;
    } else {
      LLM_CHECK_MSG(false, "некорректное значение LLM_JEPA_VIEW_TARGET: "
                               << jepa_view_target_value);
    }
  }
  // Длины токенов в байтах — для bits-per-byte.
  train_config.token_bytes.resize(static_cast<std::size_t>(config.vocab_size));
  for (int32_t id = 0; id < config.vocab_size; ++id) {
    train_config.token_bytes[static_cast<std::size_t>(id)] =
        static_cast<int32_t>(tokenizer.token_bytes(id).size());
  }

  // Имя чекпоинта включает дропаут: иначе прогоны с разными его значениями
  // затирали бы друг друга, и сравнивать было бы нечего.
  std::ostringstream name;
  name << "data/" << preset;
  if (dropout > 0.0f) {
    name << "_drop" << dropout;
  }
  name << ".llmw";
  train_config.checkpoint_path = output.empty() ? name.str() : output;

  // Снимок для возобновления кладётся рядом с чекпоинтом. Если он уже есть,
  // обучение продолжится с него — это важнее неожиданности: прогон на несколько
  // часов переживает и перезапуск машины, и случайный Ctrl-C, а начать заново
  // всегда можно, удалив снимок.
  train_config.resume_path = train_config.checkpoint_path + ".resume";

  const bool continuing = llm::train::resume_exists(train_config.resume_path);
  if (continuing) {
    std::printf("найден снимок %s — обучение продолжится с него\n",
                train_config.resume_path.c_str());
  }

  // Защита от того, что уже случилось однажды: короткий проверочный прогон
  // запустили с тем же пресетом, и он молча затёр модель, обучавшуюся два
  // часа. Заметно это стало только по качеству текста.
  //
  // Отказ, а не предупреждение: предупреждение в потоке вывода обучения никто
  // не прочтёт. Явно указанный путь снимает проверку — значит намерение
  // выражено.
  if (output.empty() && !continuing) {
    std::ifstream existing(train_config.checkpoint_path.c_str(),
                           std::ios::binary);
    if (existing.good()) {
      existing.close();
      llm::nn::Model probe(
          llm::serialize::read_config(train_config.checkpoint_path), 1);
      const int64_t done =
          llm::serialize::load_checkpoint(train_config.checkpoint_path, &probe);
      LLM_CHECK_MSG(done < steps,
                    "в " << train_config.checkpoint_path << " лежит модель, "
                         << "обученная до шага " << done
                         << ", а этот прогон дойдёт только до " << steps
                         << ". Перезаписывать её молча нельзя; укажите путь "
                            "последним аргументом, если так и задумано");
    }
  }

  const llm::train::TrainReport report =
      llm::train::train(&model, dataset, train_config);

  // Сводки по слоям/группам и истории пишутся рядом с чекпоинтом.
  const std::string history_path = train_config.checkpoint_path + ".history.csv";
  const std::string validation_path =
      train_config.checkpoint_path + ".validation.csv";
  const std::string layers_path = train_config.checkpoint_path + ".layers.csv";
  write_history_csv(report, history_path);
  write_validation_csv(report, validation_path);
  write_layers_csv(report,
                   report.has_validation_stats ? report.final_validation_stats
                                               : report.final_train_stats,
                   layers_path);

  std::printf("\nготово за %.1f мин\n", report.seconds / 60.0);
  if (report.resumed_from > 0) {
    std::printf("продолжено с шага %lld\n",
                static_cast<long long>(report.resumed_from));
  }
  std::printf("потери: начало %.4f -> конец %.4f\n",
              report.train_loss.empty() ? 0.0f : report.train_loss.front(),
              report.final_train_loss);
  std::printf("проверочные потери: %.4f\n", report.final_validation_loss);
  if (!report.validation_history.empty()) {
    const llm::train::ValidationSummary& v = report.validation_history.back();
    std::printf(
        "валидация: top1 %.2f%% top5 %.2f%% mrr %.4f ece %.4f brier %.4f "
        "bpb %.4f\n",
        100.0 * v.accuracy, 100.0 * v.top5_accuracy, v.mrr, v.ece, v.brier,
        v.bits_per_byte);
    std::printf(
        "разброс по батчам: std %.4f, 95%% CI [%.4f; %.4f], батчей %lld\n",
        v.batch_loss_std, v.ci95_low, v.ci95_high,
        static_cast<long long>(v.batches));
  }

  // Расхождение лучшего шага с последним — это переобучение, видимое одним
  // числом. Молчать о нём нельзя: прогон выглядит успешным (обучающие потери
  // падают до конца), а модель тем временем портится.
  if (report.best_step > 0 && report.best_step < steps) {
    std::printf(
        "ЛУЧШЕЕ БЫЛО РАНЬШЕ: %.4f на шаге %lld из %lld, дальше только хуже\n",
        report.best_validation_loss, static_cast<long long>(report.best_step),
        static_cast<long long>(steps));
    std::printf("  разница с концом прогона: %+.4f\n",
                report.final_validation_loss - report.best_validation_loss);
    std::printf("  сохранён именно лучший\n");
  }
  std::printf("чекпоинт: %s\n", train_config.checkpoint_path.c_str());
  const std::string metrics_path =
      train_config.checkpoint_path + ".metrics.json";
  const RunInfo run_info =
      collect_run_info(argc, argv, corpus_path, vocab_path, config);
  write_metrics_json(metrics_path, preset, config, model, dataset,
                     train_config, report, train_config.checkpoint_path,
                     run_info, emb_init_enabled ? &emb_init : nullptr);
  std::printf("метрики: %s\n", metrics_path.c_str());
  std::printf("история шагов: %s\n", history_path.c_str());
  std::printf("история валидации: %s\n", validation_path.c_str());
  std::printf("сводка слоёв: %s\n", layers_path.c_str());
  return 0;
}
