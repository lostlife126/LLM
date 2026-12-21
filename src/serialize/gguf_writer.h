// Запись файлов GGUF (формат llama.cpp / Ollama).
//
// Обратная сторона serialize/gguf.*: заголовок GGUF v3, метаданные всех
// нужных типов (числа, bool, строки, массивы), описания тензоров и данные.
// Данные тензоров передаются в порядке GGML: dims[0] — непрерывная ось
// (например, длина строки матрицы), dims[1] — число строк; значения лежат
// построчно в том же порядке, что и в файле GGUF.
//
// Поддержаны типы хранения F32, F16, Q8_0 и Q4_0. Квантованные типы кодируют
// блоки по 32 значения так же, как их читает декодер в gguf.cpp: Q8_0 —
// fp16-масштаб и 32 int8; Q4_0 — fp16-масштаб и 16 байт полубайтов
// (младший полубайт — элемент j, старший — j+16, значение (nibble - 8) * d).
// Квантование построчное, поэтому для квантованных тензоров dims[0] обязана
// делиться на 32; векторы и нормировки пишутся как F32/F16.

#ifndef LLM_SERIALIZE_GGUF_WRITER_H_
#define LLM_SERIALIZE_GGUF_WRITER_H_

#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace serialize {

enum class GgufQuant { kF32, kF16, kQ8_0, kQ4_0 };

// Имя режима для вывода и разбора аргументов: "f32", "f16", "q8_0", "q4_0".
const char* gguf_quant_name(GgufQuant quant);
GgufQuant parse_gguf_quant(const std::string& name);

class GgufWriter {
 public:
  explicit GgufWriter(const std::string& path);
  ~GgufWriter();

  GgufWriter(const GgufWriter&) = delete;
  GgufWriter& operator=(const GgufWriter&) = delete;

  void add_u32(const std::string& key, uint32_t value);
  void add_f32(const std::string& key, float value);
  void add_bool(const std::string& key, bool value);
  void add_string(const std::string& key, const std::string& value);
  void add_string_array(const std::string& key,
                        const std::vector<std::string>& values);
  void add_i32_array(const std::string& key,
                     const std::vector<int32_t>& values);
  void add_bool_array(const std::string& key,
                      const std::vector<uint8_t>& values);

  // values передаются по значению и перемещаются внутрь: тензорные данные
  // могут быть большими, лишняя копия не нужна.
  void add_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                  std::vector<float> values, GgufQuant quant);

  uint64_t tensor_count() const { return tensors_.size(); }
  uint64_t metadata_count() const { return metadata_.size(); }

  // Записывает файл целиком. Повторный вызов — ошибка.
  void finish();

 private:
  struct Meta {
    std::string key;
    uint32_t type;
    std::string payload;
  };
  struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> values;
    uint32_t type;
    uint64_t offset;
    uint64_t nbytes;
    GgufQuant quant;
  };

  void add_meta(const std::string& key, uint32_t type,
                const std::string& payload);

  std::string path_;
  std::vector<Meta> metadata_;
  std::vector<Tensor> tensors_;
  uint64_t data_size_ = 0;
  bool finished_ = false;
};

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGUF_WRITER_H_
