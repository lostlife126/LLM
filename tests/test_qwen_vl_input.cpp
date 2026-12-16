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

namespace {

using llm::nn::MropeSegment;
using llm::nn::qwen_vl_mrope_segments;

constexpr int32_t kImg = 100;
constexpr int32_t kVid = 200;

}  // namespace

LLM_TEST(QwenVlInput, SegmentsFollowTokenTypesAndTheirGrids) {
  // текст, картинка 1x4x4 (после слияния 1x2x2 = 4 токена), текст
  const std::vector<int32_t> ids = {1, 2, kImg, kImg, kImg, kImg, 3};
  std::vector<MropeSegment> seg =
      qwen_vl_mrope_segments(ids, kImg, kVid, {grid(1, 4, 4)}, {}, 2, false);
  LLM_CHECK_EQ(seg.size(), 3u);
  LLM_CHECK(!seg[0].vision && seg[0].length == 2);
  LLM_CHECK(seg[1].vision);
  LLM_CHECK_EQ(seg[1].grid_t, 1);
  LLM_CHECK_EQ(seg[1].grid_h, 2);
  LLM_CHECK_EQ(seg[1].grid_w, 2);
  LLM_CHECK(!seg[2].vision && seg[2].length == 1);
  // Позиции, выписанные руками: текст 0 1; картинка с 2: время 2 2 2 2,
  // высота 2 2 3 3, ширина 2 3 2 3; текст 4; сдвиг 5 - 7 = -2.
  const llm::nn::MropeLayout l = llm::nn::mrope_layout(seg);
  const std::vector<int64_t> t = {0, 1, 2, 2, 2, 2, 4};
  const std::vector<int64_t> h = {0, 1, 2, 2, 3, 3, 4};
  const std::vector<int64_t> w = {0, 1, 2, 3, 2, 3, 4};
  LLM_CHECK(l.positions.axis[0] == t);
  LLM_CHECK(l.positions.axis[1] == h);
  LLM_CHECK(l.positions.axis[2] == w);
  LLM_CHECK_EQ(l.delta, -2);
}

LLM_TEST(QwenVlInput, Qwen2VideoIsOneSegmentQwen3SplitsPerFrame) {
  // Видео 2x2x2 после слияния 2x1x1: два токена.
  const std::vector<int32_t> joined = {1, kVid, kVid, 8};
  std::vector<MropeSegment> a =
      qwen_vl_mrope_segments(joined, kImg, kVid, {}, {grid(2, 2, 2)}, 2, false);
  LLM_CHECK_EQ(a.size(), 3u);
  LLM_CHECK_EQ(a[1].grid_t, 2);
  LLM_CHECK_EQ(a[1].grid_h, 1);
  // Qwen3: кадры разделены текстом (метка и границы), каждому свой кусок.
  const std::vector<int32_t> framed = {1, kVid, 7, kVid, 8};
  std::vector<MropeSegment> b =
      qwen_vl_mrope_segments(framed, kImg, kVid, {}, {grid(2, 2, 2)}, 2, true);
  LLM_CHECK_EQ(b.size(), 5u);
  LLM_CHECK(b[1].vision && b[1].grid_t == 1);
  LLM_CHECK(b[3].vision && b[3].grid_t == 1);
  // Позиции: 0; кадр 1 — 1; текст 2; кадр 2 — 3; текст 4.
  const llm::nn::MropeLayout l = llm::nn::mrope_layout(b);
  const std::vector<int64_t> p = {0, 1, 2, 3, 4};
  LLM_CHECK(l.positions.axis[0] == p);
  LLM_CHECK(l.positions.axis[1] == p);
  LLM_CHECK(l.positions.axis[2] == p);
  LLM_CHECK_EQ(l.delta, 0);
  // Видео подряд без текста между кадрами при разрезании — не тот размер.
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments(joined, kImg, kVid, {}, {grid(2, 2, 2)}, 2, true));
}

LLM_TEST(QwenVlInput, SegmentsRefuseInconsistentInputs) {
  const std::vector<int32_t> ids = {kImg, kImg, kImg, kImg};
  // Нет сетки / лишняя сетка / размер куска / деление на слияние / те же id.
  LLM_EXPECT_THROWS(qwen_vl_mrope_segments(ids, kImg, kVid, {}, {}, 2, false));
  LLM_EXPECT_THROWS(qwen_vl_mrope_segments(
      ids, kImg, kVid, {grid(1, 4, 4), grid(1, 4, 4)}, {}, 2, false));
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments(ids, kImg, kVid, {grid(1, 4, 8)}, {}, 2, false));
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments(ids, kImg, kVid, {grid(1, 3, 4)}, {}, 2, false));
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments(ids, kImg, kImg, {grid(1, 4, 4)}, {}, 2, false));
  // Размер куска совпал, но высота или ширина не делится на слияние.
  LLM_EXPECT_THROWS(qwen_vl_mrope_segments({kImg, kImg, kImg}, kImg, kVid,
                                           {grid(1, 3, 4)}, {}, 2, false));
  LLM_EXPECT_THROWS(qwen_vl_mrope_segments({kImg, kImg, kImg}, kImg, kVid,
                                           {grid(1, 4, 3)}, {}, 2, false));
  // Отрицательные размеры дают «правильное» произведение.
  LLM_EXPECT_THROWS(qwen_vl_mrope_segments({kImg}, kImg, kVid,
                                           {grid(1, -2, -2)}, {}, 2, false));
  // Видео без кадров при разрезании.
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments({1}, kImg, kVid, {}, {grid(0, 2, 2)}, 2, true));
  // Лишняя сетка видео.
  LLM_EXPECT_THROWS(
      qwen_vl_mrope_segments({1}, kImg, kVid, {}, {grid(1, 2, 2)}, 2, false));
  // Без заглушек и без сеток — один текст.
  LLM_CHECK_EQ(
      qwen_vl_mrope_segments({1, 2}, kImg, kVid, {}, {}, 2, false).size(), 1u);
  LLM_CHECK_EQ(qwen_vl_mrope_segments({}, kImg, kVid, {}, {}, 2, false).size(),
               0u);
}
