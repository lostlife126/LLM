// Текст запроса Qwen-VL: число токенов, метки времени кадров Qwen3-VL,
// замена заглушек. Ожидания выписаны руками по исходникам процессоров, а не
// получены вызовом проверяемых функций.

#include <string>
#include <vector>

#include "nn/qwen_vl_input.h"
#include "testing.h"

namespace {

using llm::nn::VisionGrid;

VisionGrid grid(int64_t t, int64_t h, int64_t w) {
  VisionGrid g;
  g.t = t;
  g.h = h;
  g.w = w;
  return g;
}

}  // namespace

LLM_TEST(QwenVlInput, SoftTokenCountIsPatchesOverMergeSquared) {
  LLM_CHECK_EQ(llm::nn::qwen_vl_soft_tokens(grid(1, 4, 6), 2), 6);
  LLM_CHECK_EQ(llm::nn::qwen_vl_soft_tokens(grid(3, 4, 6), 2), 18);
  LLM_CHECK_EQ(llm::nn::qwen_vl_soft_tokens(grid(2, 3, 3), 3), 2);
  // Слияние 1 — токенов столько же, сколько патчей.
  LLM_CHECK_EQ(llm::nn::qwen_vl_soft_tokens(grid(2, 3, 5), 1), 30);
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_soft_tokens(grid(1, 3, 3), 2));
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_soft_tokens(grid(1, 4, 4), 0));
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_soft_tokens(grid(0, 4, 4), 2));
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_soft_tokens(grid(1, 0, 4), 2));
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_soft_tokens(grid(1, 4, 0), 2));
}

LLM_TEST(QwenVlInput, Qwen2ReplacementRepeatsTheToken) {
  LLM_CHECK(llm::nn::qwen2_vl_replacement("<P>", grid(1, 2, 4), 2) == "<P><P>");
  LLM_CHECK(llm::nn::qwen2_vl_replacement("x", grid(2, 2, 2), 2) == "xx");
}

LLM_TEST(QwenVlInput, Qwen3TimestampsAverageEachTemporalPatch) {
  // Кадры 0, 4, 8, 12 при 2 кадрах/с и патче 2: метки 0, 2, 4, 6; среднее
  // пар — 1 и 5.
  std::vector<double> a = llm::nn::qwen3_vl_timestamps({0, 4, 8, 12}, 2.0, 2);
  LLM_CHECK_EQ(a.size(), 2u);
  LLM_EXPECT_NEAR(a[0], 1.0, 1e-12);
  LLM_EXPECT_NEAR(a[1], 5.0, 1e-12);
  // Нечётное число кадров: последний повторяется. {0, 6, 12}, fps 3 ->
  // 0, 2, 4, 4 -> 1, 4.
  std::vector<double> b = llm::nn::qwen3_vl_timestamps({0, 6, 12}, 3.0, 2);
  LLM_CHECK_EQ(b.size(), 2u);
  LLM_EXPECT_NEAR(b[0], 1.0, 1e-12);
  LLM_EXPECT_NEAR(b[1], 4.0, 1e-12);
  // Патч 3 и два кадра: дополнение до трёх. {3, 9}, fps 3 -> 1, 3, 3 -> 2.
  std::vector<double> c = llm::nn::qwen3_vl_timestamps({3, 9}, 3.0, 3);
  LLM_CHECK_EQ(c.size(), 1u);
  LLM_EXPECT_NEAR(c[0], 2.0, 1e-12);
  // Патч 1 — метки кадров как есть.
  std::vector<double> d = llm::nn::qwen3_vl_timestamps({0, 5}, 5.0, 1);
  LLM_CHECK_EQ(d.size(), 2u);
  LLM_EXPECT_NEAR(d[0], 0.0, 1e-12);
  LLM_EXPECT_NEAR(d[1], 1.0, 1e-12);
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_timestamps({}, 2.0, 2));
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_timestamps({0}, 0.0, 2));
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_timestamps({0}, 2.0, 0));
}

LLM_TEST(QwenVlInput, Qwen3VideoReplacementIsPerFrame) {
  // Сетка 2 кадра по 2x4 патча, слияние 2: 2 токена на кадр.
  const std::string got = llm::nn::qwen3_vl_video_replacement(
      "<V>", "<s>", "<e>", grid(2, 2, 4), 2, {0.0, 1.25});
  LLM_CHECK(got == "<0.0 seconds><s><V><V><e><1.2 seconds><s><V><V><e>");
  // Округление до одного знака: 2.26 -> 2.3.
  LLM_CHECK(llm::nn::qwen3_vl_video_replacement("V", "", "", grid(1, 2, 2), 2,
                                                {2.26}) == "<2.3 seconds>V");
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_video_replacement(
      "V", "", "", grid(2, 2, 2), 2, {0.0}));
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_video_replacement(
      "V", "", "", grid(1, 2, 2), 2, {0.0, 1.0}));
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_video_replacement(
      "V", "", "", grid(1, 3, 2), 2, {0.0}));
  LLM_EXPECT_THROWS(llm::nn::qwen3_vl_video_replacement(
      "V", "", "", grid(1, 2, 2), 0, {0.0}));
}

LLM_TEST(QwenVlInput, CollapsesTheTemplateWrapperAroundVideo) {
  const std::string text = "a<s><V><e>b<s><V><e>c<s>d<V>e<e>";
  LLM_CHECK(llm::nn::qwen3_vl_collapse_video_wrapper(
                text, "<s>", "<V>", "<e>") == "a<V>b<V>c<s>d<V>e<e>");
  LLM_CHECK(llm::nn::qwen3_vl_collapse_video_wrapper("plain", "<s>", "<V>",
                                                     "<e>") == "plain");
}

LLM_TEST(QwenVlInput, ExpandsPlaceholdersInOrderPerKind) {
  const std::string text = "<I>x<V>y<I>z<V>";
  const std::string got = llm::nn::qwen_vl_expand_text(
      text, "<I>", {"i1", "i2"}, "<V>", {"v1", "v2"});
  LLM_CHECK(got == "i1xv1yi2zv2");
  // Замены не пересматриваются: токен внутри замены не раскрывается снова.
  LLM_CHECK(llm::nn::qwen_vl_expand_text("<I>", "<I>", {"<I><I>"}, "<V>", {}) ==
            "<I><I>");
  // Нет заглушек — текст как есть.
  LLM_CHECK(llm::nn::qwen_vl_expand_text("abc", "<I>", {}, "<V>", {}) == "abc");
  LLM_EXPECT_THROWS(
      llm::nn::qwen_vl_expand_text(text, "<I>", {"a"}, "<V>", {"b", "c"}));
  LLM_EXPECT_THROWS(
      llm::nn::qwen_vl_expand_text(text, "<I>", {"a", "b"}, "<V>", {"c"}));
}

LLM_TEST(QwenVlInput, ExpandKeepsTokensOfDifferentLengthApart) {
  // Токены разной длины: сдвиг после замены берётся по длине своего токена.
  LLM_CHECK(llm::nn::qwen_vl_expand_text("<IMG>-<V>-<IMG>", "<IMG>", {"1", "3"},
                                         "<V>", {"2"}) == "1-2-3");
  LLM_CHECK(llm::nn::qwen_vl_expand_text("<V>-<IMG>-<V>", "<IMG>", {"2"}, "<V>",
                                         {"1", "3"}) == "1-2-3");
  // Токен, перекрывающий сам себя: вхождения не пересекаются ("aaa" — одно).
  LLM_CHECK(llm::nn::qwen_vl_expand_text("aaa", "aa", {"X"}, "<V>", {}) ==
            "Xa");
  // Заглушки картинки и видео, налезающие друг на друга, неоднозначны.
  LLM_EXPECT_THROWS(
      llm::nn::qwen_vl_expand_text("abc", "ab", {"1"}, "bc", {"2"}));
}
