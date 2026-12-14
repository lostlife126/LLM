#include "tokenizer/char_bpe.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "core/check.h"
#include "tokenizer/utf8.h"

namespace llm {

const int32_t CharBpe::kPad;
const int32_t CharBpe::kEos;
const int32_t CharBpe::kBos;
const int32_t CharBpe::kUnk;
const int32_t CharBpe::kFirstByte;
const int32_t CharBpe::kFirstChar;

namespace {

const char* const kSpaceMark = "\xE2\x96\x81";

int64_t pack_pair(int32_t left, int32_t right) {
  return (static_cast<int64_t>(left) << 32) | static_cast<uint32_t>(right);
}

std::string byte_token_name(int byte) {
  char buffer[8];
  std::snprintf(buffer, sizeof(buffer), "<0x%02X>", byte);
  return buffer;
}

void append_json_string(const std::string& s, std::string* out) {
  out->push_back('"');
  for (std::size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"' || c == '\\') {
      out->push_back('\\');
      out->push_back(static_cast<char>(c));
    } else if (c < 0x20) {
      char buffer[8];
      std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
      *out += buffer;
    } else {
      out->push_back(static_cast<char>(c));
    }
  }
  out->push_back('"');
}

}  // namespace

CharBpe train_char_bpe(StrView text, const CharBpeOptions& options) {
  LLM_CHECK_MSG(options.coverage > 0.0 && options.coverage <= 1.0,
                "покрытие символов вне (0, 1]: " << options.coverage);

  CharBpe out;
  out.tokens.push_back("<pad>");
  out.tokens.push_back("<eos>");
  out.tokens.push_back("<bos>");
  out.tokens.push_back("<unk>");
  for (int b = 0; b < 256; ++b) {
    out.tokens.push_back(byte_token_name(b));
  }
  LLM_CHECK_MSG(options.vocab_size > CharBpe::kFirstChar,
                "словарь не может быть меньше "
                    << CharBpe::kFirstChar + 1
                    << " (особые токены, байты и хотя бы один символ)");

  // --- символы ---
  //
  // Нормализация одна: пробел -> «▁». Текст режется на символы теми же
  // правилами, что и в HfTokenizer; неверный байт — отдельный «символ» и
  // всегда идёт через байтовый токен.
  struct Glyph {
    std::string text;
    bool valid;
  };
  std::vector<Glyph> glyphs;
  std::map<std::string, int64_t> glyph_counts;
  int64_t valid_total = 0;
  for (std::size_t at = 0; at < text.size();) {
    const char first = text[at];
    Glyph glyph;
    if (first == ' ') {
      glyph.text = kSpaceMark;
      glyph.valid = true;
      ++at;
    } else {
      const Utf8Char ch = decode_utf8(text.data() + at, text.size() - at);
      glyph.text.assign(text.data() + at, static_cast<std::size_t>(ch.bytes));
      glyph.valid = ch.valid;
      at += static_cast<std::size_t>(ch.bytes);
    }
    if (glyph.valid) {
      ++glyph_counts[glyph.text];
      ++valid_total;
    }
    glyphs.push_back(glyph);
  }

  std::vector<std::pair<int64_t, std::string>> by_count;
  for (std::map<std::string, int64_t>::const_iterator it = glyph_counts.begin();
       it != glyph_counts.end(); ++it) {
    by_count.push_back(std::make_pair(it->second, it->first));
  }
  // Частые вперёд; при равенстве — по байтам, чтобы порядок не зависел от
  // стандартной библиотеки.
  std::sort(by_count.begin(), by_count.end(),
            [](const std::pair<int64_t, std::string>& a,
               const std::pair<int64_t, std::string>& b) {
              return a.first != b.first ? a.first > b.first
                                        : a.second < b.second;
            });
  std::unordered_map<std::string, int32_t> char_id;
  {
    double covered = 0.0;
    for (std::size_t i = 0; i < by_count.size(); ++i) {
      if (covered >= options.coverage * static_cast<double>(valid_total)) {
        break;
      }
      if (static_cast<int32_t>(out.tokens.size()) >= options.vocab_size) {
        break;
      }
      char_id[by_count[i].second] = static_cast<int32_t>(out.tokens.size());
      out.tokens.push_back(by_count[i].second);
      covered += static_cast<double>(by_count[i].first);
    }
  }
  const int32_t first_merge_token = static_cast<int32_t>(out.tokens.size());

  // --- слова ---
  //
  // Слияния не пересекают границ слова, и граница ставится перед каждым «▁»
  // и вокруг серии переводов строки. Иначе обучение склеило бы «of▁the» в
  // один токен, а перевод строки — с соседним словом. Байтовый токен всегда
  // слово из одного символа: «<0xC3><0xA9>» как одна строка декодер не
  // разобрал бы.
  //
  // Что это сохраняет при применении: HfTokenizer сливает весь текст разом,
  // а не по словам, но пара, пересекающая границу, ни разу не учтена при
  // обучении, значит в списке слияний её нет, и кодирование целого текста
  // равно склейке кодирований слов. Это проверяется тестом.
  std::map<std::vector<int32_t>, int64_t> word_counts;
  {
    std::vector<int32_t> word;
    bool previous_newline = false;
    const auto flush = [&word, &word_counts]() {
      if (!word.empty()) {
        ++word_counts[word];
        word.clear();
      }
    };
    for (std::size_t g = 0; g < glyphs.size(); ++g) {
      const bool mark = glyphs[g].text == kSpaceMark;
      const bool newline = glyphs[g].text == "\n";
      if (mark || newline != previous_newline) {
        flush();
      }
      previous_newline = newline;
      const std::unordered_map<std::string, int32_t>::const_iterator found =
          char_id.find(glyphs[g].text);
      if (found != char_id.end()) {
        word.push_back(found->second);
      } else {
        flush();
        for (std::size_t b = 0; b < glyphs[g].text.size(); ++b) {
          std::vector<int32_t> single(
              1, CharBpe::kFirstByte +
                     static_cast<int32_t>(
                         static_cast<unsigned char>(glyphs[g].text[b])));
          ++word_counts[single];
        }
      }
    }
    flush();
  }
  struct Word {
    std::vector<int32_t> symbols;
    int64_t count;
  };
  std::vector<Word> words;
  for (std::map<std::vector<int32_t>, int64_t>::const_iterator it =
           word_counts.begin();
       it != word_counts.end(); ++it) {
    if (it->first.size() >= 2) {  // однозначные слова пар не дают
      Word w;
      w.symbols = it->first;
      w.count = it->second;
      words.push_back(w);
    }
  }
  if (options.verbose) {
    std::printf(
        "корпус: %zu символов, %zu уникальных слов, символов в "
        "словаре %zu\n",
        glyphs.size(), words.size(), char_id.size());
  }

  std::unordered_map<std::string, int32_t> token_id;
  for (std::size_t i = 0; i < out.tokens.size(); ++i) {
    token_id[out.tokens[i]] = static_cast<int32_t>(i);
  }
  // Пары, чья склейка совпала бы с особым или байтовым токеном (корпус с
  // буквальным «<unk>»): записать такое слияние значило бы подменить токен.
  std::unordered_set<int64_t> banned;

  while (static_cast<int32_t>(out.tokens.size()) < options.vocab_size) {
    std::unordered_map<int64_t, int64_t> pair_counts;
    for (std::size_t w = 0; w < words.size(); ++w) {
      const std::vector<int32_t>& s = words[w].symbols;
      for (std::size_t i = 0; i + 1 < s.size(); ++i) {
        pair_counts[pack_pair(s[i], s[i + 1])] += words[w].count;
      }
    }

    // Лучшая пара: частота, при равенстве — меньшая пара строк. Ключ по
    // номерам не годится: номера зависят от порядка обучения, а правило
    // должно читаться из самого словаря.
    bool found = false;
    int64_t best_key = 0;
    int64_t best_count = 0;
    for (std::unordered_map<int64_t, int64_t>::const_iterator it =
             pair_counts.begin();
         it != pair_counts.end(); ++it) {
      if (banned.count(it->first) != 0) {
        continue;
      }
      bool better = !found || it->second > best_count;
      if (found && it->second == best_count) {
        const std::string& l1 =
            out.tokens[static_cast<std::size_t>(it->first >> 32)];
        const std::string& r1 =
            out.tokens[static_cast<std::size_t>(it->first & 0xffffffff)];
        const std::string& l2 =
            out.tokens[static_cast<std::size_t>(best_key >> 32)];
        const std::string& r2 =
            out.tokens[static_cast<std::size_t>(best_key & 0xffffffff)];
        better = l1 != l2 ? l1 < l2 : r1 < r2;
      }
      if (better) {
        found = true;
        best_key = it->first;
        best_count = it->second;
      }
    }
    if (!found || best_count < 2) {
      if (options.verbose) {
        std::printf("остановка: словарь %zu токенов, лучшая пара %lld раз\n",
                    out.tokens.size(), static_cast<long long>(best_count));
      }
      break;
    }

    const int32_t left = static_cast<int32_t>(best_key >> 32);
    const int32_t right = static_cast<int32_t>(best_key & 0xffffffff);
    const std::string merged_text = out.tokens[static_cast<std::size_t>(left)] +
                                    out.tokens[static_cast<std::size_t>(right)];
    int32_t merged_id;
    const std::unordered_map<std::string, int32_t>::const_iterator existing =
        token_id.find(merged_text);
    if (existing == token_id.end()) {
      merged_id = static_cast<int32_t>(out.tokens.size());
      out.tokens.push_back(merged_text);
      token_id[merged_text] = merged_id;
    } else if (existing->second < first_merge_token) {
      banned.insert(best_key);
      continue;
    } else {
      // Та же строка уже получена другой парой: токен один, слияний два.
      // Ветка не достигалась ни на одном из нескольких сотен случайных
      // корпусов (в них слияния шли строго по рангу, и два разных разбиения
      // одной строки не успевали оба появиться), а недостижимость не
      // доказана, поэтому она оставлена и не покрыта тестом.
      merged_id = existing->second;
    }
    out.merges.push_back(
        std::make_pair(out.tokens[static_cast<std::size_t>(left)],
                       out.tokens[static_cast<std::size_t>(right)]));

    for (std::size_t w = 0; w < words.size(); ++w) {
      std::vector<int32_t>& s = words[w].symbols;
      std::vector<int32_t> next;
      next.reserve(s.size());
      for (std::size_t i = 0; i < s.size();) {
        if (i + 1 < s.size() && s[i] == left && s[i + 1] == right) {
          next.push_back(merged_id);
          i += 2;
        } else {
          next.push_back(s[i]);
          ++i;
        }
      }
      s.swap(next);
    }
    if (options.verbose && out.merges.size() % 200 == 1) {
      std::printf("слияние %5zu: %-16s частота %lld\n", out.merges.size() - 1,
                  merged_text.c_str(), static_cast<long long>(best_count));
    }
  }
  return out;
}

std::string CharBpe::to_json() const {
  std::string json = "{\"version\":\"1.0\",\"added_tokens\":[";
  const char* const specials[] = {"<pad>", "<eos>", "<bos>", "<unk>"};
  for (int i = 0; i < 4; ++i) {
    json += std::string(i ? "," : "") + "{\"id\":" + std::to_string(i) +
            ",\"content\":\"" + specials[i] +
            "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
            "\"normalized\":false,\"special\":true}";
  }
  json +=
      "],\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" "
      "\"},\"content\":\"";
  json += kSpaceMark;
  json +=
      "\"},\"pre_tokenizer\":null,"
      "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":["
      "{\"SpecialToken\":{\"id\":\"<bos>\",\"type_id\":0}},"
      "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],"
      "\"special_tokens\":{}},"
      "\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
      "{\"type\":\"Replace\",\"pattern\":{\"String\":\"";
  json += kSpaceMark;
  json +=
      "\"},\"content\":\" \"},{\"type\":\"ByteFallback\"},"
      "{\"type\":\"Fuse\"}]},"
      "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\","
      "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
      "\"fuse_unk\":true,\"byte_fallback\":true,\"vocab\":{";
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (i != 0) {
      json.push_back(',');
    }
    append_json_string(tokens[i], &json);
    json += ":" + std::to_string(i);
  }
  json += "},\"merges\":[";
  for (std::size_t i = 0; i < merges.size(); ++i) {
    if (i != 0) {
      json.push_back(',');
    }
    json.push_back('[');
    append_json_string(merges[i].first, &json);
    json.push_back(',');
    append_json_string(merges[i].second, &json);
    json.push_back(']');
  }
  json += "]}}";
  return json;
}

}  // namespace llm
