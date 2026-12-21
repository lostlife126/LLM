#include "tokenizer/unicode_nfc.h"

#include <cstddef>
#include <vector>

#include "tokenizer/utf8.h"

namespace llm {
namespace {

const uint32_t kSBase = 0xAC00u;
const uint32_t kLBase = 0x1100u;
const uint32_t kVBase = 0x1161u;
const uint32_t kTBase = 0x11A7u;
const uint32_t kLCount = 19u;
const uint32_t kVCount = 21u;
const uint32_t kTCount = 28u;
const uint32_t kNCount = kVCount * kTCount;
const uint32_t kSCount = kLCount * kNCount;

void decompose_code(uint32_t code, std::vector<uint32_t>* out) {
  if (code >= kSBase && code < kSBase + kSCount) {
    const uint32_t index = code - kSBase;
    out->push_back(kLBase + index / kNCount);
    out->push_back(kVBase + (index % kNCount) / kTCount);
    const uint32_t trailing = index % kTCount;
    if (trailing != 0) {
      out->push_back(kTBase + trailing);
    }
    return;
  }
  uint32_t parts[8];
  const int count = unicode_nfc_decompose(code, parts);
  if (count == 0) {
    out->push_back(code);
    return;
  }
  for (int i = 0; i < count; ++i) {
    decompose_code(parts[i], out);
  }
}

uint32_t compose_pair(uint32_t first, uint32_t second) {
  // Хангыль: L + V и LV + T.
  if (first >= kLBase && first < kLBase + kLCount && second >= kVBase &&
      second < kVBase + kVCount) {
    return kSBase + ((first - kLBase) * kVCount + (second - kVBase)) * kTCount;
  }
  if (first >= kSBase && first < kSBase + kSCount &&
      (first - kSBase) % kTCount == 0 && second > kTBase &&
      second < kTBase + kTCount) {
    return first + (second - kTBase);
  }
  return unicode_nfc_compose(first, second);
}

void canonical_order(std::vector<uint32_t>* sequence) {
  // Сортировка вставками стабильна и не переставляет стартеры.
  for (std::size_t i = 1; i < sequence->size(); ++i) {
    const uint32_t value = (*sequence)[i];
    const int value_class =
        unicode_nfc_combining_class(value);
    if (value_class == 0) {
      continue;
    }
    std::size_t j = i;
    while (j > 0) {
      const uint32_t previous = (*sequence)[j - 1];
      const int previous_class = unicode_nfc_combining_class(previous);
      if (previous_class == 0 || previous_class <= value_class) {
        break;
      }
      (*sequence)[j] = previous;
      --j;
    }
    (*sequence)[j] = value;
  }
}

void normalize_run(const std::vector<uint32_t>& run,
                   std::vector<uint32_t>* out) {
  std::vector<uint32_t> decomposed;
  for (std::size_t i = 0; i < run.size(); ++i) {
    decompose_code(run[i], &decomposed);
  }
  canonical_order(&decomposed);
  std::vector<uint32_t> composed;
  for (std::size_t i = 0; i < decomposed.size(); ++i) {
    const uint32_t current = decomposed[i];
    if (composed.empty()) {
      composed.push_back(current);
      continue;
    }
    std::size_t starter = composed.size();
    for (std::size_t k = composed.size(); k-- > 0;) {
      if (unicode_nfc_combining_class(composed[k]) == 0) {
        starter = k;
        break;
      }
    }
    bool blocked = false;
    if (starter != composed.size()) {
      const int current_class = unicode_nfc_combining_class(current);
      for (std::size_t k = starter + 1; k < composed.size(); ++k) {
        if (unicode_nfc_combining_class(composed[k]) >= current_class) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        const uint32_t combined = compose_pair(composed[starter], current);
        if (combined != 0) {
          composed[starter] = combined;
          continue;
        }
      }
    }
    composed.push_back(current);
  }
  out->insert(out->end(), composed.begin(), composed.end());
}

}  // namespace

std::string normalize_nfc(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  std::vector<uint32_t> run;
  const auto flush = [&]() {
    if (run.empty()) {
      return;
    }
    std::vector<uint32_t> normalized;
    normalize_run(run, &normalized);
    for (std::size_t i = 0; i < normalized.size(); ++i) {
      append_utf8(normalized[i], &out);
    }
    run.clear();
  };
  for (std::size_t at = 0; at < text.size();) {
    const Utf8Char ch = decode_utf8(text.data() + at, text.size() - at);
    if (!ch.valid || ch.bytes <= 0 ||
        at + static_cast<std::size_t>(ch.bytes) > text.size()) {
      flush();
      out.push_back(text[at]);
      ++at;
      continue;
    }
    run.push_back(ch.code);
    at += static_cast<std::size_t>(ch.bytes);
  }
  flush();
  return out;
}

}  // namespace llm
