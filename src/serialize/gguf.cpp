#include "serialize/gguf.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>

#include "core/check.h"
#include "serialize/ggml_quants.h"
#include "serialize/hf_import.h"
#include "tokenizer/pretokenize.h"

namespace llm {
namespace serialize {

namespace {

// Читатель по файлу с проверкой границ: любое поле, выходящее за размер файла,
// — отказ, а не чтение мусора.
class Reader {
 public:
  Reader(std::ifstream* file, uint64_t size, const std::string& path)
      : file_(file), size_(size), path_(path) {}

  uint64_t position() { return static_cast<uint64_t>(file_->tellg()); }

  void bytes(char* out, uint64_t count) {
    LLM_CHECK_MSG(position() + count <= size_,
                  path_ << ": файл оборван (нужно ещё " << count << " байт)");
    file_->read(out, static_cast<std::streamsize>(count));
    LLM_CHECK_MSG(static_cast<uint64_t>(file_->gcount()) == count,
                  path_ << ": чтение не удалось");
  }

  uint64_t unsigned_value(int width) {
    unsigned char raw[8];
    bytes(reinterpret_cast<char*>(raw), static_cast<uint64_t>(width));
    uint64_t value = 0;
    for (int i = width - 1; i >= 0; --i) {
      value = (value << 8) | raw[i];
    }
    return value;
  }

  std::string text() {
    const uint64_t length = unsigned_value(8);
    LLM_CHECK_MSG(position() + length <= size_,
                  path_ << ": строка длиной " << length << " выходит за файл");
    std::string out(static_cast<std::size_t>(length), '\0');
    if (length != 0) {
      bytes(&out[0], length);
    }
    return out;
  }

 private:
  std::ifstream* file_;
  uint64_t size_;
  std::string path_;
};

// Типы значений (docs/gguf.md, gguf_metadata_value_type).
GgufValue read_value(Reader* in, uint32_t type, const std::string& key) {
  GgufValue out;
  switch (type) {
    case 0:  // uint8
      out.integer = static_cast<int64_t>(in->unsigned_value(1));
      return out;
    case 1:  // int8
      out.integer = static_cast<int8_t>(in->unsigned_value(1));
      return out;
    case 2:  // uint16
      out.integer = static_cast<int64_t>(in->unsigned_value(2));
      return out;
    case 3:  // int16
      out.integer = static_cast<int16_t>(in->unsigned_value(2));
      return out;
    case 4:  // uint32
      out.integer = static_cast<int64_t>(in->unsigned_value(4));
      return out;
    case 5:  // int32
      out.integer = static_cast<int32_t>(in->unsigned_value(4));
      return out;
    case 6: {  // float32
      const uint32_t bits = static_cast<uint32_t>(in->unsigned_value(4));
      float value;
      std::memcpy(&value, &bits, 4);
      out.kind = GgufValue::kFloat;
      out.number = static_cast<double>(value);
      return out;
    }
    case 7: {  // bool
      const uint64_t b = in->unsigned_value(1);
      LLM_CHECK_MSG(b <= 1, key << ": логическое значение " << b);
      out.kind = GgufValue::kBool;
      out.flag = b == 1;
      return out;
    }
    case 8:
      out.kind = GgufValue::kString;
      out.text = in->text();
      return out;
    case 9: {  // массив
      const uint32_t element = static_cast<uint32_t>(in->unsigned_value(4));
      const uint64_t count = in->unsigned_value(8);
      LLM_CHECK_MSG(count <= (1ull << 32), key << ": массив из " << count);
      out.kind = GgufValue::kArray;
      out.items.reserve(static_cast<std::size_t>(count < 1u << 20 ? count : 0));
      for (uint64_t i = 0; i < count; ++i) {
        out.items.push_back(read_value(in, element, key));
      }
      return out;
    }
    case 10:  // uint64
      out.integer = static_cast<int64_t>(in->unsigned_value(8));
      return out;
    case 11:  // int64
      out.integer = static_cast<int64_t>(in->unsigned_value(8));
      return out;
    case 12: {  // float64
      const uint64_t bits = in->unsigned_value(8);
      double value;
      std::memcpy(&value, &bits, 8);
      out.kind = GgufValue::kFloat;
      out.number = value;
      return out;
    }
    default:
      LLM_CHECK_MSG(false, key << ": неизвестный тип значения " << type);
  }
  return out;
}

}  // namespace

int64_t GgufTensorInfo::numel() const {
  int64_t n = 1;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    n *= dims[i];
  }
  return n;
}

GgufFile GgufFile::load(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  file.seekg(0, std::ios::end);
  const uint64_t size = static_cast<uint64_t>(file.tellg());
  file.seekg(0, std::ios::beg);
  Reader in(&file, size, path);

  GgufFile result;
  result.path_ = path;
  result.file_size_ = size;
  char magic[4];
  in.bytes(magic, 4);
  // «GGUF» побайтно. Порядок байт файла — младший первым (прямой порядок); у
  // файла с обратным версия при чтении выйдет огромной, и он будет отвергнут
  // ниже, но без такой подсказки причину пришлось бы искать.
  LLM_CHECK_MSG(std::memcmp(magic, "GGUF", 4) == 0,
                path << ": это не GGUF (нет сигнатуры)");
  result.version_ = static_cast<uint32_t>(in.unsigned_value(4));
  LLM_CHECK_MSG(result.version_ == 3 || result.version_ == 2,
                path << ": версия GGUF " << result.version_
                     << "; читаются 2 и 3 (версия 3 добавила обратный порядок "
                        "байт, и такие файлы мы не читаем)");
  const uint64_t tensor_count = in.unsigned_value(8);
  const uint64_t kv_count = in.unsigned_value(8);
  LLM_CHECK_MSG(tensor_count < (1u << 24) && kv_count < (1u << 24),
                path << ": " << tensor_count << " тензоров и " << kv_count
                     << " ключей — не похоже на GGUF");

  for (uint64_t i = 0; i < kv_count; ++i) {
    const std::string key = in.text();
    const uint32_t type = static_cast<uint32_t>(in.unsigned_value(4));
    LLM_CHECK_MSG(result.metadata_.find(key) == result.metadata_.end(),
                  path << ": ключ " << key << " повторён");
    result.metadata_[key] = read_value(&in, type, key);
  }

  uint64_t alignment = 32;  // умолчание, если не записано
  const std::map<std::string, GgufValue>::const_iterator align =
      result.metadata_.find("general.alignment");
  if (align != result.metadata_.end()) {
    LLM_CHECK_MSG(
        align->second.kind == GgufValue::kInteger &&
            align->second.integer > 0 &&
            (align->second.integer & (align->second.integer - 1)) == 0,
        path << ": general.alignment не степень двойки");
    alignment = static_cast<uint64_t>(align->second.integer);
  }

  std::vector<uint64_t> relative;
  for (uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo info;
    info.name = in.text();
    const uint32_t dims = static_cast<uint32_t>(in.unsigned_value(4));
    LLM_CHECK_MSG(dims >= 1 && dims <= 4, path << ": тензор " << info.name
                                               << " с " << dims
                                               << " измерениями");
    for (uint32_t d = 0; d < dims; ++d) {
      const uint64_t extent = in.unsigned_value(8);
      LLM_CHECK_MSG(extent >= 1 && extent < (1ull << 40),
                    path << ": тензор " << info.name << ", размер " << extent);
      info.dims.push_back(static_cast<int64_t>(extent));
    }
    info.type = static_cast<uint32_t>(in.unsigned_value(4));
    relative.push_back(in.unsigned_value(8));
    LLM_CHECK_MSG(result.find(info.name) == nullptr,
                  path << ": тензор " << info.name << " повторён");
    result.tensors_.push_back(info);
  }

  // Данные начинаются с ближайшего кратного выравниванию смещения после
  // описаний тензоров; смещения тензоров считаются от него.
  uint64_t data_begin = in.position();
  data_begin += (alignment - data_begin % alignment) % alignment;
  for (std::size_t i = 0; i < result.tensors_.size(); ++i) {
    GgufTensorInfo& info = result.tensors_[i];
    info.offset = data_begin + relative[i];
    if (ggml_type_supported(info.type)) {
      const GgmlType type = static_cast<GgmlType>(info.type);
      const int64_t bytes = ggml_row_bytes(type, info.numel());
      LLM_CHECK_MSG(
          info.offset + static_cast<uint64_t>(bytes) <= size,
          path << ": данные тензора " << info.name << " выходят за файл");
    }
  }
  return result;
}

bool GgufFile::has(const std::string& key) const {
  return metadata_.find(key) != metadata_.end();
}

const GgufValue& GgufFile::value(const std::string& key) const {
  const std::map<std::string, GgufValue>::const_iterator found =
      metadata_.find(key);
  LLM_CHECK_MSG(found != metadata_.end(), path_ << ": нет ключа " << key);
  return found->second;
}

int64_t GgufFile::integer(const std::string& key) const {
  const GgufValue& v = value(key);
  LLM_CHECK_MSG(v.kind == GgufValue::kInteger,
                path_ << ": ключ " << key << " не целое");
  return v.integer;
}

double GgufFile::number(const std::string& key) const {
  const GgufValue& v = value(key);
  LLM_CHECK_MSG(v.kind == GgufValue::kFloat || v.kind == GgufValue::kInteger,
                path_ << ": ключ " << key << " не число");
  return v.kind == GgufValue::kFloat ? v.number
                                     : static_cast<double>(v.integer);
}

std::string GgufFile::text(const std::string& key) const {
  const GgufValue& v = value(key);
  LLM_CHECK_MSG(v.kind == GgufValue::kString,
                path_ << ": ключ " << key << " не строка");
  return v.text;
}

const GgufTensorInfo* GgufFile::find(const std::string& name) const {
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    if (tensors_[i].name == name) {
      return &tensors_[i];
    }
  }
  return nullptr;
}

namespace {

Shape shape_of(const GgufTensorInfo& info) {
  std::vector<int64_t> reversed(info.dims.rbegin(), info.dims.rend());
  return Shape(reversed);
}

}  // namespace

Tensor GgufFile::read_rows(const std::string& name, int64_t first,
                           int64_t count) const {
  const GgufTensorInfo* info = find(name);
  LLM_CHECK_MSG(info != nullptr, path_ << ": нет тензора " << name);
  LLM_CHECK_MSG(ggml_type_supported(info->type),
                path_ << ": тензор " << name << " типа "
                      << ggml_type_name(info->type)
                      << ", которого мы не читаем");
  LLM_CHECK_MSG(info->dims.size() <= 2,
                path_ << ": тензор " << name << " с " << info->dims.size()
                      << " измерениями (эксперты?) не читается");
  const int64_t columns = info->dims[0];
  const int64_t rows = info->dims.size() == 2 ? info->dims[1] : 1;
  LLM_CHECK_MSG(first >= 0 && count >= 0 && first + count <= rows,
                path_ << ": строки тензора " << name << " вне 0.." << rows);
  const GgmlType type = static_cast<GgmlType>(info->type);
  const int64_t row_bytes = ggml_row_bytes(type, columns);
  std::vector<uint8_t> raw(static_cast<std::size_t>(row_bytes * count));
  Tensor out = Tensor::uninitialized(Shape({count, columns}));
  if (count != 0) {
    std::ifstream file(path_.c_str(), std::ios::binary);
    LLM_CHECK_MSG(file.good(), "не удалось открыть " << path_);
    file.seekg(static_cast<std::streamoff>(
        info->offset + static_cast<uint64_t>(first * row_bytes)));
    file.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
    LLM_CHECK_MSG(static_cast<std::size_t>(file.gcount()) == raw.size(),
                  path_ << ": файл оборвался на тензоре " << name);
    ggml_dequantize(type, raw.data(), count * columns, out.data());
  }
  return out;
}

Int4Weights GgufFile::read_q4_rows(const std::string& name, int64_t first,
                                   int64_t count) const {
  const GgufTensorInfo* info = find(name);
  LLM_CHECK_MSG(info != nullptr, path_ << ": нет тензора " << name);
  LLM_CHECK_MSG(info->type == static_cast<uint32_t>(GgmlType::kQ4_0) &&
                    info->dims.size() == 2,
                path_ << ": тензор " << name << " не двумерный Q4_0");
  const int64_t columns = info->dims[0];
  const int64_t rows = info->dims[1];
  LLM_CHECK_MSG(first >= 0 && count >= 0 && first + count <= rows,
                path_ << ": строки тензора " << name << " вне 0.." << rows);
  const int64_t row_bytes = ggml_row_bytes(GgmlType::kQ4_0, columns);
  std::vector<uint8_t> raw(static_cast<std::size_t>(row_bytes * count));
  if (count != 0) {
    std::ifstream file(path_.c_str(), std::ios::binary);
    LLM_CHECK_MSG(file.good(), "не удалось открыть " << path_);
    file.seekg(static_cast<std::streamoff>(
        info->offset + static_cast<uint64_t>(first * row_bytes)));
    file.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
    LLM_CHECK_MSG(static_cast<std::size_t>(file.gcount()) == raw.size(),
                  path_ << ": файл оборвался на тензоре " << name);
  }
  return ggml_q4_0_to_int4(raw.data(), count, columns);
}

Tensor GgufFile::read(const std::string& name) const {
  const GgufTensorInfo* info = find(name);
  LLM_CHECK_MSG(info != nullptr, path_ << ": нет тензора " << name);
  const int64_t columns = info->dims[0];
  const int64_t rows = info->numel() / columns;
  const Tensor matrix = read_rows(name, 0, rows);
  Tensor out = matrix.contiguous();
  return out.reshape(shape_of(*info));
}

namespace {

std::string number_text(double value) {
  std::ostringstream out;
  out << std::setprecision(17) << value;
  return out.str();
}

}  // namespace

HfConfig read_gguf_config(const GgufFile& file, int64_t max_seq_len) {
  const std::string origin = file.path();
  LLM_CHECK_MSG(file.has("general.architecture"),
                origin << ": нет general.architecture");
  const std::string arch = file.text("general.architecture");
  LLM_CHECK_MSG(
      arch == "llama" || arch == "qwen2" || arch == "qwen3",
      origin << ": архитектура \"" << arch
             << "\"; читаются llama, qwen2 и qwen3 (плотные). У "
                "прочих другие имена и перестановки тензоров, и "
                "принять их по имени значило бы собрать не ту модель");
  const std::string p = arch + ".";
  LLM_CHECK_MSG(!file.has("split.count") || file.integer("split.count") <= 1,
                origin << ": файл — один из шардов (split.count); читаются "
                          "целые файлы");
  LLM_CHECK_MSG(
      !file.has(p + "expert_count") || file.integer(p + "expert_count") == 0,
      origin << ": модель с экспертами (" << p
             << "expert_count): тензоры экспертов у GGUF — "
                "трёхмерные, и мы их не читаем");
  LLM_CHECK_MSG(!file.has(p + "attention.sliding_window") ||
                    file.integer(p + "attention.sliding_window") == 0,
                origin << ": скользящее окно внимания; не читается");

  const GgufTensorInfo* embedding = file.find("token_embd.weight");
  LLM_CHECK_MSG(embedding != nullptr && embedding->dims.size() == 2,
                origin << ": нет матрицы token_embd.weight");
  const int64_t vocab = embedding->dims[1];
  const int64_t embd = file.integer(p + "embedding_length");
  LLM_CHECK_MSG(embedding->dims[0] == embd,
                origin << ": token_embd.weight шириной " << embedding->dims[0]
                       << ", а embedding_length " << embd);
  const int64_t heads = file.integer(p + "attention.head_count");
  const int64_t kv_heads = file.has(p + "attention.head_count_kv")
                               ? file.integer(p + "attention.head_count_kv")
                               : heads;
  const int64_t head_dim = file.has(p + "attention.key_length")
                               ? file.integer(p + "attention.key_length")
                               : embd / heads;
  LLM_CHECK_MSG(!file.has(p + "attention.value_length") ||
                    file.integer(p + "attention.value_length") == head_dim,
                origin << ": длина значения не равна длине ключа");
  const int64_t rotary = file.has(p + "rope.dimension_count")
                             ? file.integer(p + "rope.dimension_count")
                             : head_dim;
  // У llama при преобразовании перестановка идёт по всей голове; поворот части
  // головы она бы не описала.
  LLM_CHECK_MSG(arch != "llama" || rotary == head_dim,
                origin << ": поворот " << rotary << " каналов из " << head_dim
                       << " у архитектуры llama не читается");

  std::ostringstream json;
  json << "{\"model_type\":\"" << arch
       << "\",\"architectures\":[\"gguf:" << arch
       << "\"],\"vocab_size\":" << vocab << ",\"hidden_size\":" << embd
       << ",\"intermediate_size\":" << file.integer(p + "feed_forward_length")
       << ",\"num_hidden_layers\":" << file.integer(p + "block_count")
       << ",\"num_attention_heads\":" << heads
       << ",\"num_key_value_heads\":" << kv_heads
       << ",\"head_dim\":" << head_dim << ",\"rms_norm_eps\":"
       << number_text(file.number(p + "attention.layer_norm_rms_epsilon"))
       << ",\"rope_theta\":"
       << number_text(file.has(p + "rope.freq_base")
                          ? file.number(p + "rope.freq_base")
                          : 10000.0)
       << ",\"tie_word_embeddings\":"
       << (file.find("output.weight") == nullptr ? "true" : "false")
       << ",\"max_position_embeddings\":" << max_seq_len;
  if (rotary != head_dim) {
    json << ",\"partial_rotary_factor\":"
         << number_text(static_cast<double>(rotary) /
                        static_cast<double>(head_dim));
  }
  const std::string scaling = file.has(p + "rope.scaling.type")
                                  ? file.text(p + "rope.scaling.type")
                                  : "none";
  if (scaling == "linear") {
    json << ",\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":"
         << number_text(file.number(p + "rope.scaling.factor")) << "}";
  } else {
    LLM_CHECK_MSG(scaling == "none", origin << ": растяжение позиций \""
                                            << scaling
                                            << "\"; читаются none и linear");
  }
  if (file.has("tokenizer.ggml.bos_token_id")) {
    json << ",\"bos_token_id\":" << file.integer("tokenizer.ggml.bos_token_id");
  }
  if (file.has("tokenizer.ggml.eos_token_id")) {
    json << ",\"eos_token_id\":" << file.integer("tokenizer.ggml.eos_token_id");
  }
  json << "}";
  HfConfig result = parse_hf_config(json.str(), origin, max_seq_len);

  // Готовые множители частот (rope_freqs.weight): llama3-масштабирование
  // конвертер превращает в таблицу по паре координат (conversion/llama.py:
  // generate_extra_tensors), а llama.cpp делит на них угол пары (ggml-cpu/
  // ops.cpp: theta / ff). У нас это делители частоты в конфигурации. Вместе с
  // линейным или другим растяжением таблица не читается: у ggml они бы
  // перемножились, а порядок и смысл этого сочетания мы не проверяли.
  const GgufTensorInfo* factors = file.find("rope_freqs.weight");
  if (factors != nullptr) {
    LLM_CHECK_MSG(scaling == "none",
                  origin << ": rope_freqs.weight вместе с растяжением \""
                         << scaling << "\" не читается");
    LLM_CHECK_MSG(factors->dims.size() == 1,
                  origin << ": rope_freqs.weight не вектор");
    const Tensor table = file.read("rope_freqs.weight").contiguous();
    const int64_t pairs = result.model.rotary_width() / 2;
    // ggml требует не меньше n_dims / 2 значений (ops.cpp: ASSERT ne[0] >=
    // n_dims / 2); лишние читателю не нужны, но таблица из другого числа пар
    // означала бы другую голову, и расхождение в меньшую сторону — отказ.
    LLM_CHECK_MSG(table.numel() >= pairs,
                  origin << ": в rope_freqs.weight " << table.numel()
                         << " значений, а пар координат " << pairs);
    result.model.rope_scaling = ops::RopeScaling::kFactors;
    result.model.rope_divisors.clear();
    for (int64_t i = 0; i < pairs; ++i) {
      result.model.rope_divisors.push_back(
          static_cast<double>(table.data()[i]));
    }
    result.model.validate();
  }
  return result;
}

namespace {

bool ends_with(const std::string& text, const std::string& suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Имя тензора GGUF -> имя HuggingFace; пусто, если не картируется.
std::string hf_name(const std::string& name, bool* query, bool* key) {
  *query = false;
  *key = false;
  if (name == "token_embd.weight") return "model.embed_tokens.weight";
  if (name == "output_norm.weight") return "model.norm.weight";
  if (name == "output.weight") return "lm_head.weight";
  if (name.compare(0, 4, "blk.") != 0) return "";
  const std::size_t dot = name.find('.', 4);
  if (dot == std::string::npos) return "";
  const std::string layer = name.substr(4, dot - 4);
  const std::string rest = name.substr(dot + 1);
  const std::string base = "model.layers." + layer + ".";
  struct Pair {
    const char* gguf;
    const char* hf;
  };
  static const Pair kMap[] = {
      {"attn_norm", "input_layernorm"},
      {"attn_q", "self_attn.q_proj"},
      {"attn_k", "self_attn.k_proj"},
      {"attn_v", "self_attn.v_proj"},
      {"attn_output", "self_attn.o_proj"},
      {"attn_q_norm", "self_attn.q_norm"},
      {"attn_k_norm", "self_attn.k_norm"},
      {"ffn_norm", "post_attention_layernorm"},
      {"ffn_gate", "mlp.gate_proj"},
      {"ffn_up", "mlp.up_proj"},
      {"ffn_down", "mlp.down_proj"},
  };
  for (std::size_t i = 0; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
    for (const char* suffix : {".weight", ".bias"}) {
      if (rest == std::string(kMap[i].gguf) + suffix) {
        *query = std::string(kMap[i].gguf) == "attn_q";
        *key = std::string(kMap[i].gguf) == "attn_k";
        return base + kMap[i].hf + suffix;
      }
    }
  }
  return "";
}

}  // namespace

SafeTensors gguf_tensors(const GgufFile& file, const HfConfig& config) {
  const std::shared_ptr<GgufFile> shared = std::make_shared<GgufFile>(file);
  const bool llama = file.text("general.architecture") == "llama";
  const int64_t heads = config.model.n_heads;
  const int64_t kv_heads = config.model.n_kv_heads;
  const int64_t head_dim = config.model.head_dim();
  std::vector<SafeTensors::Synthetic> added;
  for (std::size_t i = 0; i < file.tensors().size(); ++i) {
    const GgufTensorInfo& info = file.tensors()[i];
    if (info.name == "rope_freqs.weight") {
      continue;  // уже в конфигурации (read_gguf_config)
    }
    bool query = false;
    bool key = false;
    std::string name = hf_name(info.name, &query, &key);
    const bool mapped = !name.empty();
    if (!mapped) {
      name = info.name;
    }
    SafeTensors::Synthetic made;
    made.name = name;
    made.shape.assign(info.dims.rbegin(), info.dims.rend());
    const std::string source = info.name;
    // Перестановка строк у llama: GGUF хранит Q и K в чередующемся порядке
    // пар, HuggingFace — половинками (conversion/llama.py: permute). Здесь
    // она отменяется; наш импорт затем сам переведёт половинки в пары.
    const bool permuted = llama && mapped && (query || key);
    const int64_t groups = query ? heads : kv_heads;
    const bool bias = ends_with(info.name, ".bias");
    const Shape declared(made.shape);
    made.make = [shared, source, permuted, groups, head_dim, bias,
                 declared]() -> Tensor {
      Tensor value = shared->read(source);
      // Объявленная читателю форма и форма прочитанного обязаны совпасть.
      LLM_CHECK_MSG(value.shape() == declared,
                    source << ": объявлена форма " << declared << ", прочитана "
                           << value.shape());
      if (!permuted) {
        return value;
      }
      if (bias) {
        const Tensor column = value.reshape(Shape({value.dim(0), 1}));
        return pairs_to_halves(column, groups, head_dim, head_dim)
            .reshape(value.shape());
      }
      return pairs_to_halves(value, groups, head_dim, head_dim);
    };
    if (info.dims.size() == 2 && !permuted && ggml_type_supported(info.type)) {
      made.make_rows = [shared, source](int64_t first, int64_t count) {
        return shared->read_rows(source, first, count);
      };
    }
    // Блоки Q4_0 отдаются и как есть: загрузчику в q4 они подходят без
    // пересчёта. Только для строк, идущих в модель в файловом порядке: у Q и K
    // llama строки переставлены (permuted), и там остаётся путь через float.
    if (info.dims.size() == 2 && !permuted &&
        info.type == static_cast<uint32_t>(GgmlType::kQ4_0) &&
        info.dims[0] % kQuantBlock == 0) {
      made.make_q4_rows = [shared, source](int64_t first, int64_t count) {
        return shared->read_q4_rows(source, first, count);
      };
    }
    added.push_back(made);
  }
  return SafeTensors::from_synthetic(file.path(), added);
}

namespace {

// Строка в виде литерала JSON. Токены байтового BPE — печатные символы, но
// добавленные («особые») бывают любыми, поэтому экранируется всё, что JSON
// не допускает в строке как есть.
void json_string(const std::string& text, std::ostringstream* out) {
  *out << '"';
  for (std::size_t i = 0; i < text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c == '"' || c == '\\') {
      *out << '\\' << static_cast<char>(c);
    } else if (c < 0x20) {
      static const char* const kHex = "0123456789abcdef";
      *out << "\\u00" << kHex[c >> 4] << kHex[c & 15];
    } else {
      *out << static_cast<char>(c);
    }
  }
  *out << '"';
}

}  // namespace

std::string gguf_tokenizer_json(const GgufFile& file) {
  const std::string origin = file.path();
  LLM_CHECK_MSG(file.has("tokenizer.ggml.model"),
                origin << ": в файле нет токенизатора (tokenizer.ggml.model)");
  // llama.cpp называет байтовый BPE «gpt2». Модель «llama» — SentencePiece по
  // оценкам токенов, без списка слияний: это другой алгоритм (слияние по
  // наибольшей оценке), и подменять его слияниями по рангу значило бы
  // разбивать текст иначе.
  const std::string model = file.text("tokenizer.ggml.model");
  LLM_CHECK_MSG(model == "gpt2",
                origin << ": tokenizer.ggml.model=\"" << model
                       << "\"; читается только gpt2 (байтовый BPE)");

  // Предтокенизатор. Соответствие имён правилам взято из llama-vocab.cpp
  // (ветка по tokenizer_pre и regex_exprs для каждого типа); перечислены те
  // имена, чьё выражение у нас есть. Остальное — отказ: неверное разбиение
  // ничем себя не выдаёт.
  LLM_CHECK_MSG(file.has("tokenizer.ggml.pre"),
                origin << ": нет tokenizer.ggml.pre; llama.cpp в этом случае "
                          "берёт «default» и сам предупреждает о ухудшении "
                          "качества — угадывать разбиение мы не будем");
  const std::string pre = file.text("tokenizer.ggml.pre");
  PretokenizeRule rule = PretokenizeRule::kGpt2;
  bool ignore_merges = false;
  bool add_bos_default = false;
  if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" ||
      pre == "falcon3" || pre == "falcon-h1" || pre == "midm-2.0" ||
      pre == "jina-v5-nano") {
    rule = PretokenizeRule::kGpt4;
    ignore_merges = true;
    add_bos_default = true;
  } else if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "kormo" ||
             pre == "f2llmv2" || pre == "domyn-edge") {
    rule = PretokenizeRule::kQwen2;
  } else if (pre == "qwen35") {
    rule = PretokenizeRule::kQwen3;
  } else if (pre == "qwen4") {
    rule = PretokenizeRule::kQwen3;
    ignore_merges = true;
  } else if (pre == "gpt-2" || pre == "phi-2" || pre == "jina-es" ||
             pre == "jina-de" || pre == "gigachat" || pre == "jina-v2-es" ||
             pre == "jina-v2-de" || pre == "a.x-4.0" || pre == "mellum" ||
             pre == "modern-bert" || pre == "jina-v1-en" ||
             pre == "jina-v2-code" || pre == "roberta-bpe") {
    rule = PretokenizeRule::kGpt2;
  } else {
    LLM_CHECK_MSG(false, origin << ": tokenizer.ggml.pre=\"" << pre
                                << "\"; разбиение для него у нас не "
                                   "реализовано");
  }

  LLM_CHECK_MSG(
      file.has("tokenizer.ggml.tokens") && file.has("tokenizer.ggml.merges"),
      origin << ": нет tokenizer.ggml.tokens или .merges");
  const GgufValue& tokens = file.value("tokenizer.ggml.tokens");
  const GgufValue& merges = file.value("tokenizer.ggml.merges");
  LLM_CHECK_MSG(tokens.kind == GgufValue::kArray && !tokens.items.empty() &&
                    merges.kind == GgufValue::kArray,
                origin << ": tokens и merges должны быть массивами строк");
  const std::size_t count = tokens.items.size();
  std::vector<int64_t> types(count, 1);  // 1 — обычный токен
  if (file.has("tokenizer.ggml.token_type")) {
    const GgufValue& listed = file.value("tokenizer.ggml.token_type");
    LLM_CHECK_MSG(
        listed.kind == GgufValue::kArray && listed.items.size() == count,
        origin << ": token_type не массив длины словаря");
    for (std::size_t i = 0; i < count; ++i) {
      types[i] = listed.items[i].integer;
    }
  }

  std::ostringstream json;
  json << "{\"model\":{\"type\":\"BPE\",\"ignore_merges\":"
       << (ignore_merges ? "true" : "false") << ",\"vocab\":{";
  std::map<std::string, std::size_t> seen;
  for (std::size_t i = 0; i < count; ++i) {
    LLM_CHECK_MSG(tokens.items[i].kind == GgufValue::kString,
                  origin << ": токен " << i << " не строка");
    const std::string& content = tokens.items[i].text;
    LLM_CHECK_MSG(seen.insert(std::make_pair(content, i)).second,
                  origin << ": токен " << i << " повторяет токен "
                         << seen[content]
                         << ": в словаре JSON ключ единственный");
    json << (i == 0 ? "" : ",");
    json_string(content, &json);
    json << ':' << i;
  }
  json << "},\"merges\":[";
  for (std::size_t i = 0; i < merges.items.size(); ++i) {
    LLM_CHECK_MSG(merges.items[i].kind == GgufValue::kString &&
                      merges.items[i].text.find(' ') != std::string::npos,
                  origin << ": слияние " << i << " не вида «левое правое»");
    json << (i == 0 ? "" : ",");
    json_string(merges.items[i].text, &json);
  }
  json << "]}";

  // Токены, которые llama.cpp вырезает из текста до разбиения: неизвестный,
  // управляющие и пользовательские (cache_special_tokens в llama-vocab.cpp:
  // LLAMA_TOKEN_ATTR_CONTROL | USER_DEFINED | UNKNOWN; номера типов — из
  // llama.h: 2 неизвестный, 3 управляющий, 4 пользовательский). Вырезаются
  // они при parse_special, а у llama-cli это включено для запроса.
  json << ",\"added_tokens\":[";
  bool first = true;
  for (std::size_t i = 0; i < count; ++i) {
    if (types[i] < 2 || types[i] > 4) {
      continue;
    }
    json << (first ? "" : ",") << "{\"id\":" << i << ",\"content\":";
    json_string(tokens.items[i].text, &json);
    json << ",\"special\":" << (types[i] == 4 ? "false" : "true") << "}";
    first = false;
  }
  json << "],\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
          "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
  json_string(pretokenizer_pattern(rule), &json);
  json << "},\"behavior\":\"Isolated\",\"invert\":false},"
          "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
          "\"use_regex\":false}]},\"decoder\":{\"type\":\"ByteLevel\"}";

  // Начало последовательности. add_bos_token в файле побеждает умолчание
  // (llama-vocab.cpp: ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, ...)); у семейства
  // llama3 умолчание «да».
  bool add_bos = add_bos_default;
  if (file.has("tokenizer.ggml.add_bos_token")) {
    const GgufValue& flag = file.value("tokenizer.ggml.add_bos_token");
    LLM_CHECK_MSG(flag.kind == GgufValue::kBool,
                  origin << ": add_bos_token не логическое значение");
    add_bos = flag.flag;
  }
  if (add_bos) {
    LLM_CHECK_MSG(file.has("tokenizer.ggml.bos_token_id"),
                  origin << ": add_bos_token без bos_token_id");
    const int64_t bos = file.integer("tokenizer.ggml.bos_token_id");
    LLM_CHECK_MSG(bos >= 0 && static_cast<std::size_t>(bos) < count,
                  origin << ": bos_token_id " << bos << " вне словаря");
    json << ",\"post_processor\":{\"type\":\"TemplateProcessing\","
            "\"single\":[{\"SpecialToken\":{\"id\":";
    json_string(tokens.items[static_cast<std::size_t>(bos)].text, &json);
    json << ",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}]}";
  }
  json << "}";
  return json.str();
}

}  // namespace serialize
}  // namespace llm
