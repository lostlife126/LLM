// Вспомогательный probe: печатает parameter_count и FNV1a64(to_string())
// для всех пресетов (для фиксации регрессии старых пресетов в тестах).
// Не входит в сборку проекта; компилируется вручную с config.cpp/check.cpp.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "nn/config.h"

using llm::nn::ModelConfig;

static uint64_t fnv1a64(const std::string& text) {
  uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < text.size(); ++i) {
    hash ^= static_cast<unsigned char>(text[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

int main() {
  struct Named {
    const char* name;
    ModelConfig config;
  };
  const std::vector<Named> presets = {
      {"ablation", ModelConfig::ablation()},
      {"nano", ModelConfig::nano()},
      {"tiny", ModelConfig::tiny()},
      {"small", ModelConfig::small()},
      {"gemma1", ModelConfig::gemma1()},
      {"gemma2", ModelConfig::gemma2()},
      {"gemma3", ModelConfig::gemma3()},
      {"gemma4", ModelConfig::gemma4()},
      {"qwen2", ModelConfig::qwen2()},
      {"qwen3", ModelConfig::qwen3()},
      {"qwen35", ModelConfig::qwen35()},
      {"qwen4", ModelConfig::qwen4()},
      {"tessera", ModelConfig::tessera()},
      {"tessera_long", ModelConfig::tessera_long()},
      {"tessera_hybrid", ModelConfig::tessera_hybrid()},
      {"tessera_shared", ModelConfig::tessera_shared()},
      {"tessera_wide", ModelConfig::tessera_wide()},
      {"tessera_wide_hd64", ModelConfig::tessera_wide_hd64()},
      {"tessera_8l_wide_hd64", ModelConfig::tessera_8l_wide_hd64()},
      {"tessera_4l_wide_hd64", ModelConfig::tessera_4l_wide_hd64()},
      {"tessera_wide_shared", ModelConfig::tessera_wide_shared()},
      {"tessera_wide_hybrid", ModelConfig::tessera_wide_hybrid()},
      {"deepseek_mla", ModelConfig::deepseek_mla()},
      {"deepseek_v2", ModelConfig::deepseek_v2()},
      {"deepseek_v3", ModelConfig::deepseek_v3()},
      {"mistral_dense", ModelConfig::mistral_dense()},
      {"mistral_dense_tied", ModelConfig::mistral_dense_tied()},
  };
  for (std::size_t i = 0; i < presets.size(); ++i) {
    const std::string text = presets[i].config.to_string();
    std::printf("%s\t%lld\t%llu\n", presets[i].name,
                static_cast<long long>(presets[i].config.parameter_count()),
                static_cast<unsigned long long>(fnv1a64(text)));
  }
  const ModelConfig q = ModelConfig::qwen4();
  std::vector<int64_t> sizes;
  std::vector<int64_t> offsets;
  q.ngram_head_layout(0, &sizes, &offsets);
  std::printf("qwen4 padded=%lld heads=%lld head_dim=%lld sizes_first=%lld "
              "sizes_last=%lld\n",
              static_cast<long long>(q.qwen4_ple_padded_vocab(0)),
              static_cast<long long>(q.ngram_heads()),
              static_cast<long long>(q.ngram_head_dim()),
              static_cast<long long>(sizes.front()),
              static_cast<long long>(sizes.back()));
  std::printf("qwen4 to_string=%s\n", q.to_string().c_str());
  return 0;
}
