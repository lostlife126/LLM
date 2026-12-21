// NFC-нормализация Unicode для tokenizer.json чужих моделей (Qwen).
//
// Таблицы канонического разложения, комбинирующих классов и канонической
// композиции генерируются из базы Unicode (tools/gen_unicode_nfc_tables.py).
// Алгоритм в unicode_nfc.cpp повторяет UAX #15: каноническое разложение,
// канонический порядок меток и каноническая композиция; хангыль считается
// алгоритмически, а не таблицами.

#ifndef LLM_TOKENIZER_UNICODE_NFC_H_
#define LLM_TOKENIZER_UNICODE_NFC_H_

#include <cstdint>
#include <string>

namespace llm {

// Каноническое разложение одного code point (один шаг, без рекурсии).
// Возвращает число code points (0..8); 0 — разложения нет.
int unicode_nfc_decompose(uint32_t code, uint32_t out[8]);

// Канонический комбинирующий класс (0 — стартер).
int unicode_nfc_combining_class(uint32_t code);

// Каноническая композиция пары; 0, если пары нет.
uint32_t unicode_nfc_compose(uint32_t first, uint32_t second);

// Полная NFC-нормализация UTF-8 строки. Неверные байты UTF-8 сохраняются как
// есть и не участвуют в нормализации соседних корректных участков.
std::string normalize_nfc(const std::string& text);

}  // namespace llm

#endif  // LLM_TOKENIZER_UNICODE_NFC_H_
