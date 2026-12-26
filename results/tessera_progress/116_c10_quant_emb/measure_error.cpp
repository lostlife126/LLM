#include <cmath>
#include <cstdio>
#include <vector>

#include "autograd/node.h"
#include "nn/model.h"

using llm::autograd::NoGradGuard;
using llm::autograd::Var;
using llm::nn::Model;
using llm::nn::ModelConfig;

namespace {

struct DiffStats {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double max_prob = 0.0;
};

DiffStats compare_logits(const llm::Tensor& a, const llm::Tensor& b,
                         int64_t vocab) {
  const llm::Tensor da = a.contiguous();
  const llm::Tensor db = b.contiguous();
  DiffStats stats;
  double sum = 0.0;
  for (int64_t i = 0; i < da.numel(); ++i) {
    const double d = std::fabs(static_cast<double>(da.data()[i]) -
                               static_cast<double>(db.data()[i]));
    if (d > stats.max_abs) stats.max_abs = d;
    sum += d;
  }
  stats.mean_abs = sum / static_cast<double>(da.numel());
  return stats;
}

}  // namespace

int main() {
  ModelConfig base = ModelConfig::nano();
  base.vocab_size = 1024;
  base.validate();
  ModelConfig q8_config = base;
  q8_config.embedding_quant = 1;
  ModelConfig q4_config = base;
  q4_config.embedding_quant = 2;
  Model fp32(base, 23);
  Model q8(q8_config, 23);
  Model q4(q4_config, 23);
  std::printf("embedding bytes: fp32=%lld int8=%lld int4=%lld\n",
              static_cast<long long>(fp32.embedding_fp32_bytes()),
              static_cast<long long>(q8.embedding_storage_bytes()),
              static_cast<long long>(q4.embedding_storage_bytes()));
  std::vector<int32_t> ids = {1, 2, 3, 4, 50, 120, 300, 999};
  NoGradGuard no_grad;
  const llm::Tensor l_fp32 = fp32.forward(ids, 1, 8).value();
  const llm::Tensor l_q8 = q8.forward(ids, 1, 8).value();
  const llm::Tensor l_q4 = q4.forward(ids, 1, 8).value();
  const DiffStats d8 = compare_logits(l_q8, l_fp32, base.vocab_size);
  const DiffStats d4 = compare_logits(l_q4, l_fp32, base.vocab_size);
  std::printf("int8 vs fp32 logits: max_abs=%.6g mean_abs=%.6g\n", d8.max_abs,
              d8.mean_abs);
  std::printf("int4 vs fp32 logits: max_abs=%.6g mean_abs=%.6g\n", d4.max_abs,
              d4.mean_abs);

  Model ref8(base, 23);
  {
    std::vector<llm::nn::NamedParameter> params = ref8.parameters();
    params[0].value->value() = q8.quantized_embedding().dequantize();
  }
  const llm::Tensor l_ref8 = ref8.forward(ids, 1, 8).value();
  const DiffStats dr8 = compare_logits(l_q8, l_ref8, base.vocab_size);
  std::printf("int8 vs dequantized-fp32 logits: max_abs=%.6g mean_abs=%.6g\n",
              dr8.max_abs, dr8.mean_abs);
  return 0;
}
