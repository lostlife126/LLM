// Шаблон чата: канонические форматы Gemma 1/2/3 и Gemma 4.
//
// Проверяется не «валидность Jinja2» (интерпретатора шаблонов в проекте нет),
// а точная строка промпта: маркеры ходов, обрезка пробелов, системное
// сообщение, перенос assistant -> model, добавление хода модели.

#include <string>
#include <vector>

#include "core/check.h"
#include "testing.h"
#include "tokenizer/chat_template.h"

namespace {

std::string turn_open() { return std::string("<") + "|turn>"; }
std::string turn_close() { return std::string("<turn") + "|>"; }
std::string channel_open() { return std::string("<") + "|channel>"; }
std::string channel_close() { return std::string("<channel") + "|>"; }

std::string gemma4_template_stub() {
  // Для распознавания достаточно обоих маркеров хода Gemma 4.
  return "{{ bos_token }}" + turn_open() + "{{ role }}" + turn_close();
}

std::string gemma3_template_stub() {
  return "{{ bos_token }}{%- set first_user_prefix = '' -%}"
         "<start_of_turn>user\n{{ content }}<end_of_turn>\n";
}

std::string gemma2_template_stub() {
  return "{{ bos_token }}<start_of_turn>user\n{{ content }}<end_of_turn>\n";
}

}  // namespace

LLM_TEST(ChatTemplate, RendersGemma4UserTurn) {
  const llm::ChatTemplate tpl =
      llm::ChatTemplate::from_text(gemma4_template_stub(), "<bos>");
  LLM_CHECK(tpl.kind() == llm::ChatTemplateKind::kGemma4);
  LLM_CHECK(tpl.supports_system());
  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage user;
  user.role = "user";
  user.content = "  привет  ";
  messages.push_back(user);
  const std::string expected = std::string("<bos>") + turn_open() +
                               "user\nпривет" + turn_close() + "\n" +
                               turn_open() + "model\n";
  LLM_CHECK_EQ(tpl.render(messages, true), expected);
  // Без add_generation_prompt ход модели не открывается.
  const std::string without_prompt = std::string("<bos>") + turn_open() +
                                     "user\nпривет" + turn_close() + "\n";
  LLM_CHECK_EQ(tpl.render(messages, false), without_prompt);
}

LLM_TEST(ChatTemplate, RendersGemma4SystemHistoryAndThinking) {
  const llm::ChatTemplate tpl =
      llm::ChatTemplate::from_text(gemma4_template_stub(), "<bos>");
  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage system;
  system.role = "system";
  system.content = "  Ты — помощник.  ";
  llm::ChatMessage user;
  user.role = "user";
  user.content = "привет";
  llm::ChatMessage assistant;
  assistant.role = "assistant";
  assistant.content =
      channel_open() + "думаю" + channel_close() + "  здравствуйте  ";
  messages.push_back(system);
  messages.push_back(user);
  messages.push_back(assistant);
  const std::string expected =
      std::string("<bos>") + turn_open() + "system\nТы — помощник." +
      turn_close() + "\n" + turn_open() + "user\nпривет" + turn_close() + "\n" +
      turn_open() + "model\nздравствуйте" + turn_close() + "\n" + turn_open() +
      "model\n";
  LLM_CHECK_EQ(tpl.render(messages, true), expected);
}

LLM_TEST(ChatTemplate, RendersGemma3SystemPrefix) {
  const llm::ChatTemplate tpl =
      llm::ChatTemplate::from_text(gemma3_template_stub(), "<bos>");
  LLM_CHECK(tpl.kind() == llm::ChatTemplateKind::kGemmaTurns);
  LLM_CHECK(tpl.supports_system());
  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage system;
  system.role = "system";
  system.content = "Ты — помощник.";
  llm::ChatMessage user;
  user.role = "user";
  user.content = "  привет  ";
  llm::ChatMessage assistant;
  assistant.role = "assistant";
  assistant.content = "здравствуйте";
  messages.push_back(system);
  messages.push_back(user);
  messages.push_back(assistant);
  const std::string expected =
      "<bos><start_of_turn>user\nТы — помощник.\n\nпривет<end_of_turn>\n"
      "<start_of_turn>model\nздравствуйте<end_of_turn>\n"
      "<start_of_turn>model\n";
  LLM_CHECK_EQ(tpl.render(messages, true), expected);
}

LLM_TEST(ChatTemplate, DefaultGemmaTemplateMatchesOldPrompt) {
  const llm::ChatTemplate tpl = llm::ChatTemplate::from_text("", "<bos>");
  LLM_CHECK(tpl.kind() == llm::ChatTemplateKind::kGemmaTurns);
  LLM_CHECK(!tpl.supports_system());
  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage user;
  user.role = "user";
  user.content = "привет";
  messages.push_back(user);
  LLM_CHECK_EQ(tpl.render(messages, true),
               std::string("<bos><start_of_turn>user\nпривет<end_of_turn>\n"
                           "<start_of_turn>model\n"));
  const llm::ChatTemplate no_bos = llm::ChatTemplate::from_text("", "");
  LLM_CHECK_EQ(no_bos.render(messages, true),
               std::string("<start_of_turn>user\nпривет<end_of_turn>\n"
                           "<start_of_turn>model\n"));
}

LLM_TEST(ChatTemplate, RejectsSystemAndBadRoles) {
  const llm::ChatTemplate gemma2 =
      llm::ChatTemplate::from_text(gemma2_template_stub(), "<bos>");
  LLM_CHECK(!gemma2.supports_system());
  std::vector<llm::ChatMessage> with_system;
  llm::ChatMessage system;
  system.role = "system";
  system.content = "система";
  llm::ChatMessage user;
  user.role = "user";
  user.content = "привет";
  with_system.push_back(system);
  with_system.push_back(user);
  LLM_EXPECT_THROWS(gemma2.render(with_system, true));

  const llm::ChatTemplate gemma3 =
      llm::ChatTemplate::from_text(gemma3_template_stub(), "<bos>");
  std::vector<llm::ChatMessage> bad_order;
  llm::ChatMessage assistant;
  assistant.role = "assistant";
  assistant.content = "ответ";
  bad_order.push_back(assistant);
  LLM_EXPECT_THROWS(gemma3.render(bad_order, true));

  const llm::ChatTemplate gemma4 =
      llm::ChatTemplate::from_text(gemma4_template_stub(), "<bos>");
  std::vector<llm::ChatMessage> bad_role;
  llm::ChatMessage tool;
  tool.role = "tool";
  tool.content = "результат";
  bad_role.push_back(tool);
  LLM_EXPECT_THROWS(gemma4.render(bad_role, true));
}

LLM_TEST(ChatTemplate, RejectsUnknownTemplate) {
  const std::string chatml = std::string("<") + "|im_start|>chatml";
  LLM_EXPECT_THROWS((void)llm::ChatTemplate::from_text(chatml, "<bos>"));
}

LLM_TEST(ChatTemplate, RendersChatML) {
  const std::string start = std::string("<") + "|im_start|>";
  const std::string end = std::string("<") + "|im_end|>";
  const std::string stub = start + "{{ role }}\n{{ content }}" + end;
  const llm::ChatTemplate tpl = llm::ChatTemplate::from_text(stub, "");
  LLM_CHECK(tpl.kind() == llm::ChatTemplateKind::kChatML);
  LLM_CHECK(tpl.supports_system());
  LLM_CHECK_EQ(std::string(tpl.kind_name()), std::string("ChatML (Qwen)"));

  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage system;
  system.role = "system";
  system.content = "Ты — помощник.";
  llm::ChatMessage user;
  user.role = "user";
  user.content = "  привет  ";
  llm::ChatMessage assistant;
  assistant.role = "assistant";
  assistant.content = "здравствуйте";
  messages.push_back(system);
  messages.push_back(user);
  messages.push_back(assistant);

  // ChatML не обрезает пробелы и оставляет роль assistant как есть.
  const std::string history = start + "system\nТы — помощник." + end + "\n" +
                              start + "user\n  привет  " + end + "\n" +
                              start + "assistant\nздравствуйте" + end + "\n";
  LLM_CHECK_EQ(tpl.render(messages, true),
               history + start + "assistant\n");
  LLM_CHECK_EQ(tpl.render(messages, false), history);

  // Канонический ChatML доступен и без текста шаблона (для Qwen GGUF).
  const llm::ChatTemplate default_chatml = llm::ChatTemplate::chatml();
  LLM_CHECK(default_chatml.kind() == llm::ChatTemplateKind::kChatML);
  std::vector<llm::ChatMessage> single;
  llm::ChatMessage only_user;
  only_user.role = "user";
  only_user.content = "привет";
  single.push_back(only_user);
  LLM_CHECK_EQ(default_chatml.render(single, true),
               start + "user\nпривет" + end + "\n" + start + "assistant\n");
}

// Шаблон Qwen2.5 добавляет системное сообщение по умолчанию, если своего нет;
// Qwen3 — нет. Рассуждение ранних ответов (до последнего вопроса) в историю не
// попадает, как в шаблоне Qwen3.
LLM_TEST(ChatTemplate, ChatMLDefaultSystemAndThinkHistory) {
  const std::string start = std::string("<") + "|im_start|>";
  const std::string end = std::string("<") + "|im_end|>";
  const std::string qwen25 =
      "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
  const llm::ChatTemplate with_default = llm::ChatTemplate::from_text(
      start + "system\n" + qwen25 + end, "");
  const llm::ChatTemplate without_default =
      llm::ChatTemplate::from_text(start + "x" + end, "");
  std::vector<llm::ChatMessage> messages(1);
  messages[0].role = "user";
  messages[0].content = "привет";
  LLM_CHECK_EQ(with_default.render(messages, true),
               start + "system\n" + qwen25 + end + "\n" + start +
                   "user\nпривет" + end + "\n" + start + "assistant\n");
  LLM_CHECK_EQ(without_default.render(messages, true),
               start + "user\nпривет" + end + "\n" + start + "assistant\n");
  // Своё системное сообщение заменяет умолчание.
  std::vector<llm::ChatMessage> with_system(2);
  with_system[0].role = "system";
  with_system[0].content = "коротко";
  with_system[1] = messages[0];
  LLM_CHECK_EQ(with_default.render(with_system, false),
               start + "system\nкоротко" + end + "\n" + start +
                   "user\nпривет" + end + "\n");

  std::vector<llm::ChatMessage> history(3);
  history[0] = messages[0];
  history[1].role = "assistant";
  history[1].content = "<think>\nдумаю\n</think>\n\nответ";
  history[2].role = "user";
  history[2].content = "ещё";
  LLM_CHECK_EQ(without_default.render(history, true),
               start + "user\nпривет" + end + "\n" + start +
                   "assistant\nответ" + end + "\n" + start + "user\nещё" +
                   end + "\n" + start + "assistant\n");
}
