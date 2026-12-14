// Обучение символьного BPE (SentencePiece-подобного) — то, что читает
// HfTokenizer в символьном режиме.
//
// Байтовый Bpe (bpe.h) начинает с 256 байтов. Здесь алфавит — символы
// Unicode, которые встретились в корпусе, а редкие символы уходят в байтовые
// токены «<0xXX>» (byte_fallback). Пробел заменён на «▁» и стоит в начале
// слова, как у Gemma и Llama.
//
// Результат — словарь и список слияний, и записывается он как tokenizer.json в
// том самом виде, который разбирает HfTokenizer: так обученный нами словарь и
// чужой словарь идут через один и тот же код кодирования, и расхождения между
// «как учили» и «как применяют» быть не может по построению.
//
// Что взято из SentencePiece, а что нет. SentencePiece мы не читали и его
// поведение не воспроизводим: у него есть ещё unigram-модель и нормализация
// NFKC, а покрытие символов по умолчанию 0.9995 помнится по документации, а не
// по коду. Здесь одно: BPE с границами слов перед «▁».

#ifndef LLM_TOKENIZER_CHAR_BPE_H_
#define LLM_TOKENIZER_CHAR_BPE_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/str_view.h"

namespace llm {

struct CharBpeOptions {
  // Размер словаря целиком: особые токены, 256 байтовых, символы, слияния.
  int32_t vocab_size = 1024;
  // Доля текста, которую должны покрыть символы словаря; остальные (самые
  // редкие) идут через байтовые токены.
  double coverage = 0.9995;
  bool verbose = false;
};

struct CharBpe {
  // Номера особых токенов — как у Gemma.
  static const int32_t kPad = 0;
  static const int32_t kEos = 1;
  static const int32_t kBos = 2;
  static const int32_t kUnk = 3;
  static const int32_t kFirstByte = 4;  // дальше 256 токенов «<0xXX>»
  static const int32_t kFirstChar = 260;

  // Порядок = номер токена.
  std::vector<std::string> tokens;
  // В порядке обучения: индекс — ранг.
  std::vector<std::pair<std::string, std::string>> merges;

  // tokenizer.json в виде Gemma: нормализатор Replace, декодер
  // Sequence[Replace, ByteFallback, Fuse], шаблон «<bos> $A».
  std::string to_json() const;
};

CharBpe train_char_bpe(StrView text, const CharBpeOptions& options);

}  // namespace llm

#endif  // LLM_TOKENIZER_CHAR_BPE_H_
