#!/usr/bin/env python3
"""Генератор таблиц NFC для src/tokenizer/unicode_nfc_tables.cpp.

Запуск: python3 tools/gen_unicode_nfc_tables.py > src/tokenizer/unicode_nfc_tables.cpp
"""

import unicodedata


def canonical_decomposition(code):
    text = unicodedata.decomposition(chr(code))
    if not text or text.startswith("<"):
        return None
    return [int(part, 16) for part in text.split()]


decompose = []
compose = []
for code in range(0x110000):
    if 0xD800 <= code <= 0xDFFF:
        continue
    # Слоги хангыля раскладываются алгоритмически (см. unicode_nfc.cpp).
    # Начиная с Python 3.12 unicodedata.decomposition отдаёт для них разложение,
    # и без этой проверки в таблицу попало бы 11172 лишних записи.
    if 0xAC00 <= code <= 0xD7A3:
        continue
    parts = canonical_decomposition(code)
    if not parts:
        continue
    assert len(parts) <= 8
    decompose.append((code, parts))
    if len(parts) == 2:
        first, second = parts
        if unicodedata.normalize("NFC", chr(first) + chr(second)) == chr(code):
            compose.append((first, second, code))

compose.sort(key=lambda item: (item[0], item[1]))
combining = [
    (code, unicodedata.combining(chr(code)))
    for code in range(0x110000)
    if not (0xD800 <= code <= 0xDFFF) and unicodedata.combining(chr(code)) != 0
]

print("// Сгенерировано tools/gen_unicode_nfc_tables.py — руками не править.")
print("//")
print("// База Unicode %s (модуль unicodedata из Python)." % unicodedata.unidata_version)
print("// Разложений: %d, композиций: %d, комбинирующих классов: %d."
      % (len(decompose), len(compose), len(combining)))
print("")
print('#include "tokenizer/unicode_nfc.h"')
print("")
print("#include <cstddef>")
print("")
print("namespace llm {")
print("namespace {")
print("")
print("struct DecompEntry {")
print("  uint32_t code;")
print("  uint8_t count;")
print("  uint32_t seq[8];")
print("};")
print("")
print("const DecompEntry kDecomp[] = {")
for code, parts in decompose:
    seq = ", ".join("0x%05Xu" % part for part in parts)
    print("    {0x%05Xu, %d, {%s}}," % (code, len(parts), seq))
print("};")
print("")
print("struct CccEntry {")
print("  uint32_t code;")
print("  uint8_t value;")
print("};")
print("")
print("const CccEntry kCcc[] = {")
for code, value in combining:
    print("    {0x%05Xu, %d}," % (code, value))
print("};")
print("")
print("struct ComposeEntry {")
print("  uint32_t first;")
print("  uint32_t second;")
print("  uint32_t composed;")
print("};")
print("")
print("const ComposeEntry kCompose[] = {")
for first, second, composed in compose:
    print("    {0x%05Xu, 0x%05Xu, 0x%05Xu}," % (first, second, composed))
print("};")
print("")
print("}  // namespace")
print("")
print("int unicode_nfc_decompose(uint32_t code, uint32_t out[8]) {")
print("  std::size_t low = 0;")
print("  std::size_t high = sizeof(kDecomp) / sizeof(kDecomp[0]);")
print("  while (low < high) {")
print("    const std::size_t middle = low + (high - low) / 2;")
print("    if (code < kDecomp[middle].code) {")
print("      high = middle;")
print("    } else if (code > kDecomp[middle].code) {")
print("      low = middle + 1;")
print("    } else {")
print("      const int count = kDecomp[middle].count;")
print("      for (int i = 0; i < count; ++i) {")
print("        out[i] = kDecomp[middle].seq[i];")
print("      }")
print("      return count;")
print("    }")
print("  }")
print("  return 0;")
print("}")
print("")
print("int unicode_nfc_combining_class(uint32_t code) {")
print("  std::size_t low = 0;")
print("  std::size_t high = sizeof(kCcc) / sizeof(kCcc[0]);")
print("  while (low < high) {")
print("    const std::size_t middle = low + (high - low) / 2;")
print("    if (code < kCcc[middle].code) {")
print("      high = middle;")
print("    } else if (code > kCcc[middle].code) {")
print("      low = middle + 1;")
print("    } else {")
print("      return kCcc[middle].value;")
print("    }")
print("  }")
print("  return 0;")
print("}")
print("")
print("uint32_t unicode_nfc_compose(uint32_t first, uint32_t second) {")
print("  std::size_t low = 0;")
print("  std::size_t high = sizeof(kCompose) / sizeof(kCompose[0]);")
print("  while (low < high) {")
print("    const std::size_t middle = low + (high - low) / 2;")
print("    const ComposeEntry& entry = kCompose[middle];")
print("    if (first < entry.first ||")
print("        (first == entry.first && second < entry.second)) {")
print("      high = middle;")
print("    } else if (first > entry.first ||")
print("               (first == entry.first && second > entry.second)) {")
print("      low = middle + 1;")
print("    } else {")
print("      return entry.composed;")
print("    }")
print("  }")
print("  return 0;")
print("}")
print("")
print("}  // namespace llm")
