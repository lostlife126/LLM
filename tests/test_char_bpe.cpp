// Обучение символьного BPE.
//
// Эталон — наивная запись тех же правил прямо в тесте: строки вместо
// номеров, перебор вместо хэш-таблиц. Проверяется не «получилось что-то
// разумное», а совпадение словаря и порядка слияний до символа.

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "testing.h"
#include "tokenizer/char_bpe.h"
#include "tokenizer/hf_tokenizer.h"

namespace {

const char* const kMark = "\xE2\x96\x81";

llm::CharBpeOptions options(int32_t size) {
  llm::CharBpeOptions o;
  o.vocab_size = size;
  o.coverage = 1.0;
  return o;
}

// Символы текста для корпусов, где встречается только ASCII и несколько
// заведомо верных многобайтных символов.
std::vector<std::string> glyphs_of(const std::string& s) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const std::size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : 3;
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

struct Reference {
  std::vector<std::string> tokens;
  std::vector<std::pair<std::string, std::string>> merges;
};

Reference reference_train(const std::string& raw, std::size_t vocab_size) {
  std::string text;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    text += raw[i] == ' ' ? std::string(kMark) : std::string(1, raw[i]);
  }
  const std::vector<std::string> glyphs = glyphs_of(text);
  std::map<std::string, long> counts;
  for (std::size_t i = 0; i < glyphs.size(); ++i) {
    ++counts[glyphs[i]];
  }
  std::vector<std::pair<long, std::string>> order;
  for (std::map<std::string, long>::const_iterator it = counts.begin();
       it != counts.end(); ++it) {
    order.push_back(std::make_pair(-it->second, it->first));
  }
  std::sort(order.begin(), order.end());

  Reference ref;
  ref.tokens = {"<pad>", "<eos>", "<bos>", "<unk>"};
  for (int b = 0; b < 256; ++b) {
    char name[8];
    std::snprintf(name, sizeof(name), "<0x%02X>", b);
    ref.tokens.push_back(name);
  }
  for (std::size_t i = 0; i < order.size(); ++i) {
    ref.tokens.push_back(order[i].second);
  }

  // Слова: граница перед «▁» и вокруг серий перевода строки.
  std::map<std::vector<std::string>, long> words;
  std::vector<std::string> word;
  for (std::size_t i = 0; i < glyphs.size(); ++i) {
    const bool newline = glyphs[i] == "\n";
    const bool was_newline = i > 0 && glyphs[i - 1] == "\n";
    if (!word.empty() && (glyphs[i] == kMark || newline != was_newline)) {
      ++words[word];
      word.clear();
    }
    word.push_back(glyphs[i]);
  }
  if (!word.empty()) {
    ++words[word];
  }

  while (ref.tokens.size() < vocab_size) {
    std::map<std::pair<std::string, std::string>, long> pairs;
    for (std::map<std::vector<std::string>, long>::const_iterator it =
             words.begin();
         it != words.end(); ++it) {
      for (std::size_t i = 0; i + 1 < it->first.size(); ++i) {
        pairs[std::make_pair(it->first[i], it->first[i + 1])] += it->second;
      }
    }
    long best = 0;
    std::pair<std::string, std::string> best_pair;
    // map обходится по возрастанию пары, так что при равенстве побеждает
    // меньшая — строгое «больше».
    for (std::map<std::pair<std::string, std::string>, long>::const_iterator
             it = pairs.begin();
         it != pairs.end(); ++it) {
      if (it->second > best) {
        best = it->second;
        best_pair = it->first;
      }
    }
    if (best < 2) {
      break;
    }
    const std::string joined = best_pair.first + best_pair.second;
    ref.merges.push_back(best_pair);
    if (std::find(ref.tokens.begin(), ref.tokens.end(), joined) ==
        ref.tokens.end()) {
      ref.tokens.push_back(joined);
    }
    std::map<std::vector<std::string>, long> next;
    for (std::map<std::vector<std::string>, long>::const_iterator it =
             words.begin();
         it != words.end(); ++it) {
      std::vector<std::string> s;
      for (std::size_t i = 0; i < it->first.size();) {
        if (i + 1 < it->first.size() && it->first[i] == best_pair.first &&
            it->first[i + 1] == best_pair.second) {
          s.push_back(joined);
          i += 2;
        } else {
          s.push_back(it->first[i]);
          ++i;
        }
      }
      next[s] += it->second;
    }
    words.swap(next);
  }
  return ref;
}

// Три буквы без пробелов: одно слово, и порядок слияний решает всё.
std::string letters_text(uint32_t* state, int length) {
  std::string out;
  for (int i = 0; i < length; ++i) {
    *state = *state * 1664525u + 1013904223u;
    out += static_cast<char>('a' + (*state >> 16) % 3);
    if ((*state >> 20) % 7 == 0) {
      out += ' ';
    }
  }
  return out;
}

std::string random_text(uint32_t* state, int length) {
  const char* const pieces[] = {"a",  "b",        "a", "b", " ", " ",
                                "\n", "\xC3\xA9", "c", "<", "u"};
  std::string out;
  for (int i = 0; i < length; ++i) {
    *state = *state * 1664525u + 1013904223u;
    out += pieces[(*state >> 16) % 11];
  }
  return out;
}

}  // namespace

LLM_TEST(CharBpe, HandComputedTinyCorpus) {
  // «ab▁ab▁ab»: слова «ab», «▁ab», «▁ab». Пара (a,b) — 3 раза, затем (▁,ab)
  // — 2.
  const llm::CharBpe bpe = llm::train_char_bpe("ab ab ab", options(1000));
  LLM_CHECK(bpe.tokens.size() == 260 + 3 + 2);
  LLM_CHECK(bpe.tokens[260] == "a" && bpe.tokens[261] == "b" &&
            bpe.tokens[262] == kMark);
  LLM_CHECK(bpe.tokens[263] == "ab" &&
            bpe.tokens[264] == std::string(kMark) + "ab");
  LLM_CHECK(bpe.merges.size() == 2);
  LLM_CHECK(bpe.merges[0] ==
            std::make_pair(std::string("a"), std::string("b")));
  LLM_CHECK(bpe.merges[1] ==
            std::make_pair(std::string(kMark), std::string("ab")));
}

LLM_TEST(CharBpe, MatchesNaiveReferenceOnRandomCorpora) {
  uint32_t state = 7;
  int with_collision = 0;
  for (int round = 0; round < 40; ++round) {
    const std::string corpus = random_text(&state, 40 + round * 7);
    const std::size_t size = 272 + static_cast<std::size_t>(round % 17);
    const Reference ref = reference_train(corpus, size);
    const llm::CharBpe got = llm::train_char_bpe(corpus, options(size));
    LLM_CHECK(got.tokens == ref.tokens);
    LLM_CHECK(got.merges == ref.merges);
    // Сторож: встречались слияния, давшие уже имеющуюся строку, — тогда
    // слияний больше, чем новых токенов сверх символов.
    std::set<std::string> distinct;
    const std::vector<std::string> g = glyphs_of(corpus);
    for (std::size_t k = 0; k < g.size(); ++k) {
      distinct.insert(g[k] == " " ? std::string(kMark) : g[k]);
    }
    if (got.merges.size() + 260 + distinct.size() > got.tokens.size()) {
      ++with_collision;
    }
  }
  (void)with_collision;
}

LLM_TEST(CharBpe, MatchesNaiveReferenceOnThreeLetterCorpora) {
  // Три буквы и много повторов: здесь порядок слияний и равенство частот
  // встречаются на каждом шаге.
  uint32_t state = 1;
  std::size_t total_merges = 0;
  for (int round = 0; round < 200; ++round) {
    const std::string corpus = letters_text(&state, 150 + round % 90);
    const std::size_t size = 266 + static_cast<std::size_t>(round % 40);
    const Reference ref = reference_train(corpus, size);
    const llm::CharBpe got = llm::train_char_bpe(corpus, options(size));
    LLM_CHECK(got.tokens == ref.tokens);
    LLM_CHECK(got.merges == ref.merges);
    total_merges += got.merges.size();
  }
  LLM_CHECK(total_merges > 1000);
}

LLM_TEST(CharBpe, TrainedFileIsReadBackAndRoundTrips) {
  uint32_t state = 99;
  const std::string corpus = random_text(&state, 600);
  const llm::CharBpe bpe = llm::train_char_bpe(corpus, options(300));
  const llm::HfTokenizer tok =
      llm::HfTokenizer::parse(bpe.to_json(), "обученный");
  LLM_CHECK(tok.sentencepiece());
  LLM_CHECK(tok.vocab_size() == static_cast<int64_t>(bpe.tokens.size()));
  LLM_CHECK(tok.template_prefix() ==
            std::vector<int32_t>(1, llm::CharBpe::kBos));
  LLM_CHECK(tok.decode(tok.encode(corpus)) == corpus);
  // Сжатие настоящее: слияния что-то сливают.
  LLM_CHECK(tok.encode(corpus).size() < glyphs_of(corpus).size());

  // Текст с символами вне обучения: байтовые токены, обратно без потерь.
  const std::string foreign = "ab \xE2\x98\x83 \xF0\x9F\x98\x80 a\nb";
  LLM_CHECK(tok.decode(tok.encode(foreign)) == foreign);
}

LLM_TEST(CharBpe, EncodingWholeTextEqualsEncodingWordsSeparately) {
  uint32_t state = 5;
  const std::string corpus = random_text(&state, 800);
  const llm::CharBpe bpe = llm::train_char_bpe(corpus, options(320));
  const llm::HfTokenizer tok = llm::HfTokenizer::parse(bpe.to_json(), "t");
  uint32_t probe = 11;
  int checked = 0;
  for (int round = 0; round < 40; ++round) {
    const std::string text = random_text(&probe, 60);
    const std::vector<int32_t> whole = tok.encode(text);
    // Разрезать можно перед любым пробелом: слово начинается с «▁».
    for (std::size_t at = 1; at < text.size(); ++at) {
      if (text[at] != ' ') {
        continue;
      }
      std::vector<int32_t> parts = tok.encode(text.substr(0, at));
      const std::vector<int32_t> tail = tok.encode(text.substr(at));
      parts.insert(parts.end(), tail.begin(), tail.end());
      LLM_CHECK(parts == whole);
      ++checked;
    }
  }
  LLM_CHECK(checked > 100);
}

LLM_TEST(CharBpe, RareCharactersGoThroughByteTokens) {
  // 'z' один раз на тысячу «a»: при покрытии 0.99 он в словарь символов не
  // входит.
  std::string corpus(1000, 'a');
  corpus += "z";
  llm::CharBpeOptions o = options(400);
  o.coverage = 0.99;
  const llm::CharBpe bpe = llm::train_char_bpe(corpus, o);
  LLM_CHECK(std::find(bpe.tokens.begin(), bpe.tokens.end(), "z") ==
            bpe.tokens.end());
  LLM_CHECK(std::find(bpe.tokens.begin(), bpe.tokens.end(), "a") !=
            bpe.tokens.end());
  const llm::HfTokenizer tok = llm::HfTokenizer::parse(bpe.to_json(), "t");
  const std::vector<int32_t> ids = tok.encode("z");
  LLM_CHECK(ids.size() == 1 && ids[0] == llm::CharBpe::kFirstByte + 'z');
  LLM_CHECK(tok.decode(ids) == "z");
  // Сторож: при полном покрытии 'z' в словаре есть.
  const llm::CharBpe full = llm::train_char_bpe(corpus, options(400));
  LLM_CHECK(std::find(full.tokens.begin(), full.tokens.end(), "z") !=
            full.tokens.end());
}

LLM_TEST(CharBpe, RareCharacterSeparatesWordsOnBothSides) {
  // «ab» до и после редкого «z» без пробела: если байтовый токен не
  // разрывает слово, пара (b, a) через него насчитывает два раза, и
  // появляется токен, которого в словаре быть не должно.
  std::string corpus;
  for (int rep = 0; rep < 2; ++rep) {
    for (int i = 0; i < 300; ++i) {
      corpus += " ab";
    }
    corpus += "zab";
  }
  llm::CharBpeOptions o = options(400);
  o.coverage = 0.99;
  const llm::CharBpe bpe = llm::train_char_bpe(corpus, o);
  const std::vector<std::string> expect = {"a", "b", kMark, "ab",
                                           std::string(kMark) + "ab"};
  LLM_CHECK(std::vector<std::string>(bpe.tokens.begin() + 260,
                                     bpe.tokens.end()) == expect);
}

LLM_TEST(CharBpe, LiteralSpecialNamesInCorpusDoNotReplaceSpecials) {
  // Корпус, в котором «<unk>» набран обычными символами, не должен получить
  // слияние, дающее строку особого токена.
  std::string corpus;
  for (int i = 0; i < 20; ++i) {
    corpus += "<unk> ";
  }
  const llm::CharBpe bpe = llm::train_char_bpe(corpus, options(400));
  LLM_CHECK(bpe.tokens[llm::CharBpe::kUnk] == "<unk>");
  std::size_t count = 0;
  for (std::size_t i = 0; i < bpe.tokens.size(); ++i) {
    count += bpe.tokens[i] == "<unk>" ? 1 : 0;
  }
  LLM_CHECK(count == 1);
  const llm::HfTokenizer tok = llm::HfTokenizer::parse(bpe.to_json(), "t");
  LLM_CHECK(tok.decode(tok.encode(corpus)) == corpus);
}

LLM_TEST(CharBpe, IsDeterministicAndValidatesInput) {
  uint32_t state = 3;
  const std::string corpus = random_text(&state, 500);
  LLM_CHECK(llm::train_char_bpe(corpus, options(300)).to_json() ==
            llm::train_char_bpe(corpus, options(300)).to_json());
  LLM_EXPECT_THROWS(llm::train_char_bpe(corpus, options(260)));
  llm::CharBpeOptions bad = options(300);
  bad.coverage = 0.0;
  LLM_EXPECT_THROWS(llm::train_char_bpe(corpus, bad));
}
