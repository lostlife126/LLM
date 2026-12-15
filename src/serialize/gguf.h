// Чтение файлов GGUF (llama.cpp): контейнер, метаданные, тензоры.
//
// Источники (прочитаны): docs/gguf.md (ggml) — структура файла, типы значений,
// выравнивание; gguf-py (`gguf_reader.py`, `constants.py`) — порядок измерений
// (в файле от быстрого к медленному, у нас наоборот), имена тензоров и ключи;
// ggml-quants.c — блоки (см. ggml_quants.h); conversion/llama.py — перестановка
// строк Q и K у архитектуры llama. Файлов настоящих моделей у нас нет.
//
// Читаются архитектуры llama, qwen2 и qwen3 (плотные). Веса разворачиваются в
// float при чтении (по одной матрице), а сам файл показывается импорту как
// набор тензоров с именами и раскладкой HuggingFace — дальше работает прежний
// импорт (см. gguf_tensors).

#ifndef LLM_SERIALIZE_GGUF_H_
#define LLM_SERIALIZE_GGUF_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "serialize/hf_config.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {

// Значение метаданных: число, строка, логическое либо массив.
struct GgufValue {
  enum Kind { kInteger, kFloat, kBool, kString, kArray };
  Kind kind = kInteger;
  int64_t integer = 0;  // знаковые и беззнаковые до 2^63
  double number = 0.0;
  bool flag = false;
  std::string text;
  std::vector<GgufValue> items;
};

struct GgufTensorInfo {
  std::string name;
  // Измерения в порядке файла: первое — самое быстрое (число столбцов у
  // матрицы «выход, вход»).
  std::vector<int64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;  // от начала файла
  // Число элементов: произведение измерений (1 у скаляра без измерений).
  int64_t numel() const;
};

class GgufFile {
 public:
  // Читает заголовок, метаданные и перечень тензоров; сами значения тензоров
  // не читаются (их отдаёт read). Нет файла или формат не наш — исключение с
  // путём и причиной.
  static GgufFile load(const std::string& path);

  const std::string& path() const { return path_; }
  uint32_t version() const { return version_; }

  // Есть ли такой ключ метаданных (например, "general.architecture").
  bool has(const std::string& key) const;
  // Значение ключа как есть; нет ключа — исключение с именем.
  const GgufValue& value(const std::string& key) const;
  // Типизированный доступ: несоответствие вида — отказ с именем ключа.
  int64_t integer(const std::string& key) const;
  // number принимает и вещественные, и целые значения (целое приводится к
  // double); text — только строку.
  double number(const std::string& key) const;
  std::string text(const std::string& key) const;

  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  // Описание тензора по имени или nullptr, если такого нет.
  const GgufTensorInfo* find(const std::string& name) const;

  // Тензор целиком во float, формой «с медленного к быстрому» (обратной
  // порядку измерений файла): матрица (выход, вход) приходит как есть.
  Tensor read(const std::string& name) const;

  // Строки матрицы: first..first+count подряд, без чтения всей матрицы.
  Tensor read_rows(const std::string& name, int64_t first, int64_t count) const;

  // Те же строки Q4_0-тензора, но блоками, без разворачивания во float: см.
  // ggml_q4_0_to_int4. Отказ для тензора другого типа.
  Int4Weights read_q4_rows(const std::string& name, int64_t first,
                           int64_t count) const;

 private:
  std::string path_;
  uint32_t version_ = 0;
  std::map<std::string, GgufValue> metadata_;
  std::vector<GgufTensorInfo> tensors_;
  uint64_t file_size_ = 0;
};

// Описание модели: строится из метаданных в тот же config.json-вид, что читает
// parse_hf_config, и разбирается им — значения по умолчанию и проверки общие.
// Для архитектур llama, qwen2, qwen3. Отказ на всё, чего мы не читаем:
// эксперты, окно, масштаб llama3 (тензор rope_freqs), YaRN, незнакомая
// архитектура, шарды.
HfConfig read_gguf_config(const GgufFile& file, int64_t max_seq_len);

// Тензоры файла под именами и в раскладке HuggingFace (у llama — после
// обратной перестановки строк Q и K), разворачиваемые лениво. Некартируемые
// тензоры остаются под своими именами и попадут в report.unused.
SafeTensors gguf_tensors(const GgufFile& file, const HfConfig& config);

// Токенизатор из метаданных: текст tokenizer.json, который читает
// HfTokenizer::parse. Читается байтовый BPE (tokenizer.ggml.model = gpt2) с
// предтокенизатором из tokenizer.ggml.pre — тот, чьё выражение у нас есть;
// SentencePiece-модель («llama») и незнакомый pre — отказ.
std::string gguf_tokenizer_json(const GgufFile& file);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGUF_H_
