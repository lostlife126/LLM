#include "serialize/checkpoint.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "core/check.h"

namespace llm {
namespace serialize {
namespace {

const uint32_t kMagic = 0x574d4c4cu;  // "LLMW" в little-endian
const uint32_t kVersion =
    25;  // 2 — развилки, 3 — QK-норма и z-loss, 4 — дропаут,
         // 5 — архитектурные поля Gemma 1/2/3,
         // 6 — механизмы Gemma 4 (PLE, shared KV, per-layer массивы, rope_freqs),
         // 7 — attention_bias (Qwen2/Qwen2.5),
         // 8 — mlp_bias и rope_scaling (linear/yarn/llama3),
         // 9 — Qwen3.5 (гибридные слои, параметры Gated DeltaNet, partial RoPE,
         //     выходной гейт внимания),
         // 10 — Tessera (per-layer RoPE theta/partial RoPE, явная карта shared KV
         //      и low-rank поправки shared KV),
         // 11 — DeepSeek MLA (mla_kv_rank, mla_rope_dim),
         // 12 — DeepSeekMoE (routed/shared эксперты, scoring/balance),
         // 13 — DeepSeek-V3 MTP (mtp_depth, mtp_loss_weight),
         // 14 — aux-loss-free bias-балансировка MoE (moe_balance_bias_gamma),
         // 15 — низкоранговые tied-эмбеддинги (embedding_rank),
         // 16 — cross-layer memory bus (rank/source/target),
         // 17 — surprise-gated event memory (rank/layer),
         // 18 — dynamic hierarchical segmentation (rank/layer),
         // 19 — phasor attention (rank/layer),
         // 20 — context-to-weights hypernet (rank/layer),
         // 21 — latent what-if branching (count/rank/layer),
         // 22 — differentiable register file (count/rank/layer),
         // 23 — зарезервирована веткой 63 (hamiltonian residual),
         // 25 — value_residual (Aurelia),
         // 24 — Qwen4 core (MoE shared sigmoid gate, norm_topk_prob,
         //      shared_expert_hidden, aux-loss global, GDN output gate)
         //      + Qwen4 HC / Gated Residual (hc_count, hc_lowrank)

// Метка представления чисел. Если файл читают на машине с другим порядком
// байтов или другим форматом float, эти два значения не совпадут, и загрузка
// откажется вместо того, чтобы выдать правдоподобный мусор.
const uint32_t kEndianMarker = 0x01020304u;
const float kFloatMarker = 1.5f;

template <typename T>
void write_pod(std::ofstream* file, const T& value) {
  file->write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream* file, const std::string& path) {
  T value;
  file->read(reinterpret_cast<char*>(&value), sizeof(T));
  LLM_CHECK_MSG(file->good(), "файл " << path << " оборвался при чтении");
  return value;
}

void write_string(std::ofstream* file, const std::string& text) {
  write_pod<uint32_t>(file, static_cast<uint32_t>(text.size()));
  file->write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string read_string(std::ifstream* file, const std::string& path) {
  const uint32_t length = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(length < (1u << 20), "неправдоподобная длина имени в " << path);
  std::string text(length, '\0');
  file->read(&text[0], static_cast<std::streamsize>(length));
  LLM_CHECK_MSG(file->good(), "файл " << path << " оборвался при чтении имени");
  return text;
}

void write_config(std::ofstream* file, const nn::ModelConfig& config) {
  write_pod<int64_t>(file, config.vocab_size);
  write_pod<int64_t>(file, config.d_model);
  write_pod<int64_t>(file, config.n_layers);
  write_pod<int64_t>(file, config.n_heads);
  write_pod<int64_t>(file, config.n_kv_heads);
  write_pod<int64_t>(file, config.max_seq_len);
  write_pod<int64_t>(file, config.ffn_hidden);
  write_pod<float>(file, config.rope_theta);
  write_pod<float>(file, config.norm_eps);
  write_pod<float>(file, config.init_std);
  write_pod<uint8_t>(file, config.tie_embeddings ? 1 : 0);
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.norm));
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.position));
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.ffn));
  write_pod<uint8_t>(file, config.post_norm ? 1 : 0);
  write_pod<uint8_t>(file, config.qk_norm ? 1 : 0);
  write_pod<float>(file, config.z_loss_coef);
  write_pod<float>(file, config.dropout);
  // Версия 5: параметры архитектур Gemma 1/2/3.
  write_pod<int64_t>(file, config.head_dim_override);
  write_pod<uint8_t>(file, config.scale_embeddings ? 1 : 0);
  write_pod<uint8_t>(file, config.sandwich_norm ? 1 : 0);
  write_pod<float>(file, config.attn_logit_softcapping);
  write_pod<float>(file, config.final_logit_softcapping);
  write_pod<int64_t>(file, config.sliding_window);
  write_pod<int64_t>(file, config.sliding_window_pattern);
  write_pod<float>(file, config.rope_local_theta);
  write_pod<float>(file, config.attn_scale_scalar);
  // Версия 6: механизмы Gemma 4.
  write_pod<int64_t>(file, config.shared_kv_layers);
  write_pod<int64_t>(file, config.ple_dim);
  write_pod<uint8_t>(file, config.v_norm ? 1 : 0);
  write_pod<uint8_t>(file, config.layer_output_scale ? 1 : 0);
  write_pod<uint32_t>(file,
                      static_cast<uint32_t>(config.layer_head_dim.size()));
  for (std::size_t i = 0; i < config.layer_head_dim.size(); ++i) {
    write_pod<int64_t>(file, config.layer_head_dim[i]);
  }
  write_pod<uint32_t>(file,
                      static_cast<uint32_t>(config.layer_ffn_hidden.size()));
  for (std::size_t i = 0; i < config.layer_ffn_hidden.size(); ++i) {
    write_pod<int64_t>(file, config.layer_ffn_hidden[i]);
  }
  write_pod<uint32_t>(file,
                      static_cast<uint32_t>(config.layer_sliding.size()));
  for (std::size_t i = 0; i < config.layer_sliding.size(); ++i) {
    write_pod<uint8_t>(file, config.layer_sliding[i]);
  }
  write_pod<uint32_t>(file, static_cast<uint32_t>(config.rope_freqs.size()));
  for (std::size_t i = 0; i < config.rope_freqs.size(); ++i) {
    write_pod<float>(file, config.rope_freqs[i]);
  }
  // Версия 7: свободные члены проекций внимания (Qwen2/Qwen2.5).
  write_pod<uint8_t>(file, config.attention_bias ? 1 : 0);
  // Версия 8: свободные члены FFN и масштабирование RoPE.
  write_pod<uint8_t>(file, config.mlp_bias ? 1 : 0);
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.rope_scaling));
  write_pod<float>(file, config.rope_scaling_factor);
  write_pod<int64_t>(file, config.rope_scaling_original_max);
  write_pod<float>(file, config.rope_beta_fast);
  write_pod<float>(file, config.rope_beta_slow);
  write_pod<float>(file, config.rope_low_freq_factor);
  write_pod<float>(file, config.rope_high_freq_factor);
  write_pod<float>(file, config.rope_attention_factor);
  // Версия 9: Qwen3.5.
  write_pod<int64_t>(file, config.full_attention_interval);
  write_pod<uint32_t>(
      file, static_cast<uint32_t>(config.layer_linear_attention.size()));
  for (std::size_t i = 0; i < config.layer_linear_attention.size(); ++i) {
    write_pod<uint8_t>(file, config.layer_linear_attention[i]);
  }
  write_pod<int64_t>(file, config.linear_conv_kernel);
  write_pod<int64_t>(file, config.linear_key_head_dim);
  write_pod<int64_t>(file, config.linear_value_head_dim);
  write_pod<int64_t>(file, config.linear_num_key_heads);
  write_pod<int64_t>(file, config.linear_num_value_heads);
  write_pod<int64_t>(file, config.partial_rope_dim);
  write_pod<uint8_t>(file, config.attn_output_gate ? 1 : 0);
  // Версия 10: Tessera.
  write_pod<uint32_t>(file,
                      static_cast<uint32_t>(config.layer_rope_theta.size()));
  for (std::size_t i = 0; i < config.layer_rope_theta.size(); ++i) {
    write_pod<float>(file, config.layer_rope_theta[i]);
  }
  write_pod<uint32_t>(
      file, static_cast<uint32_t>(config.layer_partial_rope_dim.size()));
  for (std::size_t i = 0; i < config.layer_partial_rope_dim.size(); ++i) {
    write_pod<int64_t>(file, config.layer_partial_rope_dim[i]);
  }
  write_pod<uint32_t>(file,
                      static_cast<uint32_t>(config.layer_kv_sources.size()));
  for (std::size_t i = 0; i < config.layer_kv_sources.size(); ++i) {
    write_pod<int64_t>(file, config.layer_kv_sources[i]);
  }
  write_pod<int64_t>(file, config.shared_kv_rank);
  // Версия 11: DeepSeek MLA.
  write_pod<int64_t>(file, config.mla_kv_rank);
  write_pod<int64_t>(file, config.mla_rope_dim);
  // Версия 12: DeepSeekMoE.
  write_pod<int64_t>(file, config.n_routed_experts);
  write_pod<int64_t>(file, config.top_k_experts);
  write_pod<int64_t>(file, config.n_shared_experts);
  write_pod<int64_t>(file, config.moe_ffn_hidden);
  write_pod<uint8_t>(file, config.moe_sigmoid_score ? 1 : 0);
  write_pod<float>(file, config.moe_aux_loss_coef);
  write_pod<float>(file, config.moe_routed_scale);
  // Версия 13: DeepSeek-V3 MTP.
  write_pod<int64_t>(file, config.mtp_depth);
  write_pod<float>(file, config.mtp_loss_weight);
  // Версия 14: aux-loss-free bias-балансировка MoE.
  write_pod<float>(file, config.moe_balance_bias_gamma);
  // Версия 15: низкоранговые tied-эмбеддинги.
  write_pod<int64_t>(file, config.embedding_rank);
  // Версия 16: cross-layer memory bus.
  write_pod<int64_t>(file, config.cross_memory_rank);
  write_pod<int64_t>(file, config.cross_memory_source_layer);
  write_pod<int64_t>(file, config.cross_memory_target_layer);
  // Версия 17: surprise-gated event memory.
  write_pod<int64_t>(file, config.event_memory_rank);
  write_pod<int64_t>(file, config.event_memory_layer);
  // Версия 18: динамическая иерархическая сегментация.
  write_pod<int64_t>(file, config.segment_rank);
  write_pod<int64_t>(file, config.segment_layer);
  // Версия 19: phasor attention.
  write_pod<int64_t>(file, config.phasor_rank);
  write_pod<int64_t>(file, config.phasor_layer);
  // Версия 20: context-to-weights hypernet.
  write_pod<int64_t>(file, config.hyper_rank);
  write_pod<int64_t>(file, config.hyper_layer);
  // Версия 21: latent what-if branching.
  write_pod<int64_t>(file, config.branch_count);
  write_pod<int64_t>(file, config.branch_rank);
  write_pod<int64_t>(file, config.branch_layer);
  // Версия 22: дифференцируемая регистровая машина.
  write_pod<int64_t>(file, config.register_count);
  write_pod<int64_t>(file, config.register_rank);
  write_pod<int64_t>(file, config.register_layer);
  // Версия 24: Qwen4 core.
  write_pod<uint8_t>(file, config.moe_shared_sigmoid_gate ? 1 : 0);
  write_pod<uint8_t>(file, config.moe_norm_topk_prob ? 1 : 0);
  write_pod<int64_t>(file, config.shared_expert_hidden);
  write_pod<uint8_t>(file, config.moe_aux_loss_global ? 1 : 0);
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.linear_output_gate));
  // Версия 24 (этап 2): Qwen4 HC / Gated Residual.
  write_pod<int64_t>(file, config.hc_count);
  write_pod<int64_t>(file, config.hc_lowrank);
  // Версия 24 (этап 3): Qwen4 PLE / hashed n-gram embeddings.
  write_pod<int64_t>(file, config.ngram_size);
  write_pod<int64_t>(file, config.heads_per_ngram);
  write_pod<int64_t>(file, config.ngram_vocab_size_base);
  write_pod<int64_t>(file, config.ngram_vocab_divisor);
  write_pod<int64_t>(file, config.ple_embed_dim);
  write_pod<int64_t>(file, config.ple_conv_kernel_size);
  write_pod<int64_t>(file, config.ple_seed);
  write_pod<int64_t>(file, config.ple_eos_token_id);
  write_pod<uint32_t>(file, static_cast<uint32_t>(config.ple_layer_ids.size()));
  for (std::size_t i = 0; i < config.ple_layer_ids.size(); ++i) {
    write_pod<int64_t>(file, config.ple_layer_ids[i]);
  }
  // Версия 25: value-residual.
  write_pod<uint8_t>(file, config.value_residual ? 1 : 0);
}

// Версия 1 не знала про архитектурные развилки. Их значения по умолчанию —
// ровно те, с которыми она и писалась (RMSNorm, pre-norm, RoPE, SwiGLU),
// поэтому старые чекпоинты читаются без потерь, и переобучать модель из-за
// смены формата не нужно.
nn::ModelConfig read_config_body(std::ifstream* file, const std::string& path,
                                 uint32_t version) {
  nn::ModelConfig config;
  config.vocab_size = read_pod<int64_t>(file, path);
  config.d_model = read_pod<int64_t>(file, path);
  config.n_layers = read_pod<int64_t>(file, path);
  config.n_heads = read_pod<int64_t>(file, path);
  config.n_kv_heads = read_pod<int64_t>(file, path);
  config.max_seq_len = read_pod<int64_t>(file, path);
  config.ffn_hidden = read_pod<int64_t>(file, path);
  config.rope_theta = read_pod<float>(file, path);
  config.norm_eps = read_pod<float>(file, path);
  config.init_std = read_pod<float>(file, path);
  config.tie_embeddings = read_pod<uint8_t>(file, path) != 0;
  if (version >= 2) {
    config.norm = static_cast<nn::NormKind>(read_pod<uint8_t>(file, path));
    config.position =
        static_cast<nn::PositionKind>(read_pod<uint8_t>(file, path));
    config.ffn = static_cast<nn::FfnKind>(read_pod<uint8_t>(file, path));
    config.post_norm = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 3) {
    config.qk_norm = read_pod<uint8_t>(file, path) != 0;
    config.z_loss_coef = read_pod<float>(file, path);
  }
  if (version >= 4) {
    // Дропаут на веса не влияет вовсе — он существует только при обучении, —
    // поэтому старые чекпоинты читаются с нулём и остаются правильными.
    config.dropout = read_pod<float>(file, path);
  }
  if (version >= 5) {
    config.head_dim_override = read_pod<int64_t>(file, path);
    config.scale_embeddings = read_pod<uint8_t>(file, path) != 0;
    config.sandwich_norm = read_pod<uint8_t>(file, path) != 0;
    config.attn_logit_softcapping = read_pod<float>(file, path);
    config.final_logit_softcapping = read_pod<float>(file, path);
    config.sliding_window = read_pod<int64_t>(file, path);
    config.sliding_window_pattern = read_pod<int64_t>(file, path);
    config.rope_local_theta = read_pod<float>(file, path);
    config.attn_scale_scalar = read_pod<float>(file, path);
  }
  if (version >= 6) {
    config.shared_kv_layers = read_pod<int64_t>(file, path);
    config.ple_dim = read_pod<int64_t>(file, path);
    config.v_norm = read_pod<uint8_t>(file, path) != 0;
    config.layer_output_scale = read_pod<uint8_t>(file, path) != 0;
    const uint32_t head_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(head_count < (1u << 20),
                  "неправдоподобная длина layer_head_dim в " << path);
    config.layer_head_dim.resize(head_count);
    for (uint32_t i = 0; i < head_count; ++i) {
      config.layer_head_dim[i] = read_pod<int64_t>(file, path);
    }
    const uint32_t ffn_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(ffn_count < (1u << 20),
                  "неправдоподобная длина layer_ffn_hidden в " << path);
    config.layer_ffn_hidden.resize(ffn_count);
    for (uint32_t i = 0; i < ffn_count; ++i) {
      config.layer_ffn_hidden[i] = read_pod<int64_t>(file, path);
    }
    const uint32_t sliding_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(sliding_count < (1u << 20),
                  "неправдоподобная длина layer_sliding в " << path);
    config.layer_sliding.resize(sliding_count);
    for (uint32_t i = 0; i < sliding_count; ++i) {
      config.layer_sliding[i] = read_pod<uint8_t>(file, path);
    }
    const uint32_t freqs_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(freqs_count < (1u << 20),
                  "неправдоподобная длина rope_freqs в " << path);
    config.rope_freqs.resize(freqs_count);
    for (uint32_t i = 0; i < freqs_count; ++i) {
      config.rope_freqs[i] = read_pod<float>(file, path);
    }
  }
  if (version >= 7) {
    config.attention_bias = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 8) {
    config.mlp_bias = read_pod<uint8_t>(file, path) != 0;
    const uint8_t scaling = read_pod<uint8_t>(file, path);
    LLM_CHECK_MSG(scaling <= 3, "неизвестный вид rope_scaling в " << path);
    config.rope_scaling = static_cast<nn::ModelConfig::RopeScalingKind>(scaling);
    config.rope_scaling_factor = read_pod<float>(file, path);
    config.rope_scaling_original_max = read_pod<int64_t>(file, path);
    config.rope_beta_fast = read_pod<float>(file, path);
    config.rope_beta_slow = read_pod<float>(file, path);
    config.rope_low_freq_factor = read_pod<float>(file, path);
    config.rope_high_freq_factor = read_pod<float>(file, path);
    config.rope_attention_factor = read_pod<float>(file, path);
  }
  if (version >= 9) {
    config.full_attention_interval = read_pod<int64_t>(file, path);
    const uint32_t linear_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(linear_count < (1u << 20),
                  "неправдоподобная длина layer_linear_attention в " << path);
    config.layer_linear_attention.resize(linear_count);
    for (uint32_t i = 0; i < linear_count; ++i) {
      config.layer_linear_attention[i] = read_pod<uint8_t>(file, path);
    }
    config.linear_conv_kernel = read_pod<int64_t>(file, path);
    config.linear_key_head_dim = read_pod<int64_t>(file, path);
    config.linear_value_head_dim = read_pod<int64_t>(file, path);
    config.linear_num_key_heads = read_pod<int64_t>(file, path);
    config.linear_num_value_heads = read_pod<int64_t>(file, path);
    config.partial_rope_dim = read_pod<int64_t>(file, path);
    config.attn_output_gate = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 10) {
    const uint32_t rope_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(rope_count < (1u << 20),
                  "неправдоподобная длина layer_rope_theta в " << path);
    config.layer_rope_theta.resize(rope_count);
    for (uint32_t i = 0; i < rope_count; ++i) {
      config.layer_rope_theta[i] = read_pod<float>(file, path);
    }
    const uint32_t partial_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(partial_count < (1u << 20),
                  "неправдоподобная длина layer_partial_rope_dim в " << path);
    config.layer_partial_rope_dim.resize(partial_count);
    for (uint32_t i = 0; i < partial_count; ++i) {
      config.layer_partial_rope_dim[i] = read_pod<int64_t>(file, path);
    }
    const uint32_t kv_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(kv_count < (1u << 20),
                  "неправдоподобная длина layer_kv_sources в " << path);
    config.layer_kv_sources.resize(kv_count);
    for (uint32_t i = 0; i < kv_count; ++i) {
      config.layer_kv_sources[i] = read_pod<int64_t>(file, path);
    }
    config.shared_kv_rank = read_pod<int64_t>(file, path);
  }
  if (version >= 11) {
    config.mla_kv_rank = read_pod<int64_t>(file, path);
    config.mla_rope_dim = read_pod<int64_t>(file, path);
  }
  if (version >= 12) {
    config.n_routed_experts = read_pod<int64_t>(file, path);
    config.top_k_experts = read_pod<int64_t>(file, path);
    config.n_shared_experts = read_pod<int64_t>(file, path);
    config.moe_ffn_hidden = read_pod<int64_t>(file, path);
    config.moe_sigmoid_score = read_pod<uint8_t>(file, path) != 0;
    config.moe_aux_loss_coef = read_pod<float>(file, path);
    config.moe_routed_scale = read_pod<float>(file, path);
  }
  if (version >= 13) {
    config.mtp_depth = read_pod<int64_t>(file, path);
    config.mtp_loss_weight = read_pod<float>(file, path);
  }
  if (version >= 14) {
    config.moe_balance_bias_gamma = read_pod<float>(file, path);
  }
  if (version >= 15) {
    config.embedding_rank = read_pod<int64_t>(file, path);
  }
  if (version >= 16) {
    config.cross_memory_rank = read_pod<int64_t>(file, path);
    config.cross_memory_source_layer = read_pod<int64_t>(file, path);
    config.cross_memory_target_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 17) {
    config.event_memory_rank = read_pod<int64_t>(file, path);
    config.event_memory_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 18) {
    config.segment_rank = read_pod<int64_t>(file, path);
    config.segment_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 19) {
    config.phasor_rank = read_pod<int64_t>(file, path);
    config.phasor_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 20) {
    config.hyper_rank = read_pod<int64_t>(file, path);
    config.hyper_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 21) {
    config.branch_count = read_pod<int64_t>(file, path);
    config.branch_rank = read_pod<int64_t>(file, path);
    config.branch_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 22) {
    config.register_count = read_pod<int64_t>(file, path);
    config.register_rank = read_pod<int64_t>(file, path);
    config.register_layer = read_pod<int64_t>(file, path);
  }
  if (version >= 24) {
    config.moe_shared_sigmoid_gate = read_pod<uint8_t>(file, path) != 0;
    config.moe_norm_topk_prob = read_pod<uint8_t>(file, path) != 0;
    config.shared_expert_hidden = read_pod<int64_t>(file, path);
    config.moe_aux_loss_global = read_pod<uint8_t>(file, path) != 0;
    const uint8_t gate = read_pod<uint8_t>(file, path);
    config.hc_count = read_pod<int64_t>(file, path);
    config.hc_lowrank = read_pod<int64_t>(file, path);
    config.ngram_size = read_pod<int64_t>(file, path);
    config.heads_per_ngram = read_pod<int64_t>(file, path);
    config.ngram_vocab_size_base = read_pod<int64_t>(file, path);
    config.ngram_vocab_divisor = read_pod<int64_t>(file, path);
    config.ple_embed_dim = read_pod<int64_t>(file, path);
    config.ple_conv_kernel_size = read_pod<int64_t>(file, path);
    config.ple_seed = read_pod<int64_t>(file, path);
    config.ple_eos_token_id = read_pod<int64_t>(file, path);
    const uint32_t ple_layer_count = read_pod<uint32_t>(file, path);
    LLM_CHECK_MSG(ple_layer_count <= 1024,
                  "чекпоинт " << path << ": слишком много ple_layer_ids");
    for (uint32_t i = 0; i < ple_layer_count; ++i) {
      config.ple_layer_ids.push_back(read_pod<int64_t>(file, path));
    }
    LLM_CHECK_MSG(gate <= 1,
                  "неизвестная активация выходного гейта GDN в " << path);
    config.linear_output_gate = static_cast<nn::OutputGateAct>(gate);
  }
  if (version >= 25) {
    config.value_residual = read_pod<uint8_t>(file, path) != 0;
  }
  config.validate();
  return config;
}

// Возвращает версию формата: она нужна дальше, чтобы решить, есть ли в файле
// поля архитектурных развилок.
uint32_t read_header(std::ifstream* file, const std::string& path) {
  LLM_CHECK_MSG(read_pod<uint32_t>(file, path) == kMagic,
                "файл " << path << " не является чекпоинтом");
  const uint32_t version = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(version >= 1 && version <= kVersion,
                "версия чекпоинта "
                    << version
                    << " не поддержана: эта сборка читает версии с 1 по "
                    << kVersion);
  LLM_CHECK_MSG(read_pod<uint32_t>(file, path) == kEndianMarker,
                "чекпоинт " << path << " записан с другим порядком байтов");
  LLM_CHECK_MSG(read_pod<float>(file, path) == kFloatMarker,
                "чекпоинт " << path << " записан с другим форматом float");
  return version;
}

}  // namespace

void save_checkpoint(const std::string& path, nn::Model* model, int64_t step) {
  LLM_CHECK(model != nullptr);
  // Запись идёт во временный файл, и им подменяется чекпоинт только после
  // успешного закрытия: обрыв или нехватка места посреди записи не должны
  // уничтожать предыдущий (например, лучший) чекпоинт. Раньше ошибка финального
  // сброса буфера при закрытии не проверялась вовсе.
  const std::string temporary = path + ".tmp";
  {
    std::ofstream file(temporary.c_str(), std::ios::binary);
    LLM_CHECK_MSG(file.good(), "не удалось открыть для записи: " << temporary);

    write_pod<uint32_t>(&file, kMagic);
    write_pod<uint32_t>(&file, kVersion);
    write_pod<uint32_t>(&file, kEndianMarker);
    write_pod<float>(&file, kFloatMarker);
    write_config(&file, model->config());
    write_pod<int64_t>(&file, step);

    const std::vector<nn::NamedParameter> parameters = model->parameters();
    write_pod<uint32_t>(&file, static_cast<uint32_t>(parameters.size()));

    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const Tensor& value = parameters[i].value->value();
      LLM_CHECK(value.is_contiguous());
      write_string(&file, parameters[i].name);
      write_pod<uint32_t>(&file, static_cast<uint32_t>(value.rank()));
      for (int axis = 0; axis < value.rank(); ++axis) {
        write_pod<int64_t>(&file, value.dim(axis));
      }
      file.write(reinterpret_cast<const char*>(value.data()),
                 static_cast<std::streamsize>(value.numel() * sizeof(float)));
    }
    file.close();
    if (!file) {
      std::remove(temporary.c_str());
      LLM_CHECK_MSG(false, "ошибка записи в " << temporary);
    }
  }
  // На POSIX rename заменяет файл атомарно; Windows отказывает, если цель
  // существует, и там старый файл приходится удалить заранее.
  if (std::rename(temporary.c_str(), path.c_str()) != 0) {
    std::remove(path.c_str());
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
      std::remove(temporary.c_str());
      LLM_CHECK_MSG(false, "не удалось заменить чекпоинт " << path);
    }
  }
}

nn::ModelConfig read_config(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);
  const uint32_t version = read_header(&file, path);
  return read_config_body(&file, path, version);
}

int64_t load_checkpoint(const std::string& path, nn::Model* model) {
  LLM_CHECK(model != nullptr);
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);

  const uint32_t version = read_header(&file, path);
  const nn::ModelConfig stored = read_config_body(&file, path, version);
  const nn::ModelConfig& current = model->config();
  // Сравнение по всем полям, а не по to_string(): та показывает только форму
  // модели, а веса несовместимы и при расхождении в theta для RoPE или в
  // epsilon нормировки, когда форма совпадает.
  LLM_CHECK_MSG(stored == current,
                "чекпоинт описывает другую модель:\n  в файле: "
                    << stored.to_string()
                    << "\n  в памяти: " << current.to_string());

  const int64_t step = read_pod<int64_t>(&file, path);
  const uint32_t count = read_pod<uint32_t>(&file, path);

  std::vector<nn::NamedParameter> parameters = model->parameters();
  LLM_CHECK_MSG(count == parameters.size(),
                "в чекпоинте " << count << " тензоров, а модели нужно "
                               << parameters.size());

  for (uint32_t i = 0; i < count; ++i) {
    const std::string name = read_string(&file, path);
    LLM_CHECK_MSG(name == parameters[i].name,
                  "порядок параметров разошёлся: в файле '"
                      << name << "', ожидался '" << parameters[i].name << "'");

    Tensor& value = parameters[i].value->value();
    const uint32_t rank = read_pod<uint32_t>(&file, path);
    LLM_CHECK_MSG(rank == static_cast<uint32_t>(value.rank()),
                  "у параметра " << name << " в файле ранг " << rank);
    for (uint32_t axis = 0; axis < rank; ++axis) {
      const int64_t size = read_pod<int64_t>(&file, path);
      LLM_CHECK_MSG(size == value.dim(static_cast<int>(axis)),
                    "у параметра " << name << " разошлась ось " << axis);
    }

    file.read(reinterpret_cast<char*>(value.data()),
              static_cast<std::streamsize>(value.numel() * sizeof(float)));
    LLM_CHECK_MSG(file.good(),
                  "файл " << path << " оборвался на параметре " << name);
  }
  return step;
}

}  // namespace serialize
}  // namespace llm
