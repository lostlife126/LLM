#include "serialize/hf_import.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "core/check.h"

namespace llm {
namespace serialize {
namespace {

std::string layer_prefix(int64_t layer) {
  std::ostringstream out;
  out << "model.layers." << layer << ".";
  return out.str();
}

std::string block_prefix(int64_t layer) {
  std::ostringstream out;
  out << "block." << layer << ".";
  return out.str();
}

// Транспонирование (rows, columns) -> (columns, rows).
//
// Отдельной функцией, а не через наши виды с перестановкой осей: результат
// должен быть плотным, потому что дальше он копируется в веса побайтно.
Tensor transpose_matrix(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t rows = input.dim(0);
  const int64_t columns = input.dim(1);
  Tensor out = Tensor::uninitialized(Shape({columns, rows}));
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < columns; ++column) {
      out(column, row) = input(row, column);
    }
  }
  return out;
}

void copy_into(const Tensor& source, autograd::Var* destination,
               const std::string& name, int64_t* values_copied) {
  Tensor& target = destination->value();
  LLM_CHECK_MSG(source.rank() == target.rank(),
                "у " << name << " ранг " << source.rank() << ", а нужен "
                     << target.rank());
  for (int axis = 0; axis < source.rank(); ++axis) {
    LLM_CHECK_MSG(source.dim(axis) == target.dim(axis),
                  "у " << name << " ось " << axis << " равна "
                       << source.dim(axis) << ", а нужна " << target.dim(axis));
  }
  const Tensor dense = source.contiguous();
  std::copy(dense.data(), dense.data() + dense.numel(), target.data());
  *values_copied += dense.numel();
}

// Ищет параметр модели по имени. Имена у нас складываются из префиксов, и
// опечатка в префиксе дала бы «параметр не найден» на ровном месте, поэтому
// сообщение показывает, что вообще есть.
autograd::Var* find_parameter(std::vector<nn::NamedParameter>* parameters,
                              const std::string& name) {
  for (std::size_t i = 0; i < parameters->size(); ++i) {
    if ((*parameters)[i].name == name) {
      return (*parameters)[i].value;
    }
  }
  std::ostringstream available;
  for (std::size_t i = 0; i < parameters->size() && i < 6; ++i) {
    available << (i == 0 ? "" : ", ") << (*parameters)[i].name;
  }
  LLM_CHECK_MSG(false, "в модели нет параметра "
                           << name << "; есть: " << available.str() << ", ...");
  return nullptr;
}

}  // namespace

// Перестановка каналов внутри каждой головы: половинки -> соседние пары.
//
// Вход — матрица (heads * head_dim, in_features) в раскладке transformers,
// то есть до транспонирования. Строка — это выходной канал, и переставляются
// именно строки.
Tensor halves_to_pairs(const Tensor& input, int64_t heads, int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 2);
  LLM_CHECK_EQ(input.dim(0), heads * head_dim);
  const int64_t width = input.dim(1);
  const int64_t half = head_dim / 2;

  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        // Наш канал 2*pair — их канал pair; наш 2*pair+1 — их pair + half.
        out(base + 2 * pair, column) = input(base + pair, column);
        out(base + 2 * pair + 1, column) = input(base + half + pair, column);
      }
    }
  }
  return out;
}

// Обратная перестановка: соседние пары -> половинки.
Tensor pairs_to_halves(const Tensor& input, int64_t heads, int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 2);
  LLM_CHECK_EQ(input.dim(0), heads * head_dim);
  const int64_t width = input.dim(1);
  const int64_t half = head_dim / 2;

  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + pair, column) = input(base + 2 * pair, column);
        out(base + half + pair, column) = input(base + 2 * pair + 1, column);
      }
    }
  }
  return out;
}

Tensor halves_to_pairs_vector(const Tensor& input, int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), head_dim);
  const int64_t half = head_dim / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t pair = 0; pair < half; ++pair) {
    out(2 * pair) = input(pair);
    out(2 * pair + 1) = input(half + pair);
  }
  return out;
}

Tensor pairs_to_halves_vector(const Tensor& input, int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), head_dim);
  const int64_t half = head_dim / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t pair = 0; pair < half; ++pair) {
    out(pair) = input(2 * pair);
    out(half + pair) = input(2 * pair + 1);
  }
  return out;
}

Tensor halves_to_pairs_heads(const Tensor& input, int64_t heads,
                             int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), heads * head_dim);
  const int64_t half = head_dim / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      out(base + 2 * pair) = input(base + pair);
      out(base + 2 * pair + 1) = input(base + half + pair);
    }
  }
  return out;
}

Tensor pairs_to_halves_heads(const Tensor& input, int64_t heads,
                             int64_t head_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), heads * head_dim);
  const int64_t half = head_dim / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      out(base + pair) = input(base + 2 * pair);
      out(base + half + pair) = input(base + 2 * pair + 1);
    }
  }
  return out;
}

// Qwen3.5: частичный RoPE вращает первые rope_dim каналов головы (половинки
// внутри этого отрезка). Внутренняя раскладка — соседние пары; остальные
// каналы остаются на месте. Для q_proj на голову идут [query, gate], поэтому
// переставляется только первая половина блока головы.
int64_t qwen35_effective_rope(int64_t head_dim, int64_t rope_dim) {
  return rope_dim > 0 ? rope_dim : head_dim;
}

Tensor qwen35_halves_to_pairs(const Tensor& input, int64_t heads,
                              int64_t head_dim, int64_t rope_dim,
                              bool with_gate) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t block = with_gate ? 2 * head_dim : head_dim;
  LLM_CHECK_EQ(input.dim(0), heads * block);
  const int64_t rope = qwen35_effective_rope(head_dim, rope_dim);
  const int64_t half = rope / 2;
  const int64_t width = input.dim(1);
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * block;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + 2 * pair, column) = input(base + pair, column);
        out(base + 2 * pair + 1, column) =
            input(base + half + pair, column);
      }
    }
    for (int64_t c = rope; c < head_dim; ++c) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + c, column) = input(base + c, column);
      }
    }
    if (with_gate) {
      const int64_t gate_base = base + head_dim;
      for (int64_t c = 0; c < head_dim; ++c) {
        for (int64_t column = 0; column < width; ++column) {
          out(gate_base + c, column) = input(gate_base + c, column);
        }
      }
    }
  }
  return out;
}

Tensor qwen35_pairs_to_halves(const Tensor& input, int64_t heads,
                              int64_t head_dim, int64_t rope_dim,
                              bool with_gate) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t block = with_gate ? 2 * head_dim : head_dim;
  LLM_CHECK_EQ(input.dim(0), heads * block);
  const int64_t rope = qwen35_effective_rope(head_dim, rope_dim);
  const int64_t half = rope / 2;
  const int64_t width = input.dim(1);
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * block;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + pair, column) = input(base + 2 * pair, column);
        out(base + half + pair, column) =
            input(base + 2 * pair + 1, column);
      }
    }
    for (int64_t c = rope; c < head_dim; ++c) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + c, column) = input(base + c, column);
      }
    }
    if (with_gate) {
      const int64_t gate_base = base + head_dim;
      for (int64_t c = 0; c < head_dim; ++c) {
        for (int64_t column = 0; column < width; ++column) {
          out(gate_base + c, column) = input(gate_base + c, column);
        }
      }
    }
  }
  return out;
}

Tensor qwen35_halves_to_pairs_vector(const Tensor& input, int64_t head_dim,
                                     int64_t rope_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), head_dim);
  const int64_t rope = qwen35_effective_rope(head_dim, rope_dim);
  const int64_t half = rope / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t pair = 0; pair < half; ++pair) {
    out(2 * pair) = input(pair);
    out(2 * pair + 1) = input(half + pair);
  }
  for (int64_t c = rope; c < head_dim; ++c) {
    out(c) = input(c);
  }
  return out;
}

Tensor qwen35_pairs_to_halves_vector(const Tensor& input, int64_t head_dim,
                                     int64_t rope_dim) {
  LLM_CHECK_EQ(input.rank(), 1);
  LLM_CHECK_EQ(input.dim(0), head_dim);
  const int64_t rope = qwen35_effective_rope(head_dim, rope_dim);
  const int64_t half = rope / 2;
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t pair = 0; pair < half; ++pair) {
    out(pair) = input(2 * pair);
    out(half + pair) = input(2 * pair + 1);
  }
  for (int64_t c = rope; c < head_dim; ++c) {
    out(c) = input(c);
  }
  return out;
}

Tensor qwen35_permute_value_heads(const Tensor& input, int64_t axis,
                                  int64_t offset, int64_t key_heads,
                                  int64_t values_per_key, int64_t head_size,
                                  bool to_tiled) {
  LLM_CHECK_MSG(input.rank() == 1 || input.rank() == 2,
                "перестановка голов значений: ранг " << input.rank());
  LLM_CHECK_MSG(axis >= 0 && axis < input.rank(),
                "перестановка голов значений: ось " << axis);
  LLM_CHECK_MSG(key_heads > 0 && values_per_key > 0 && head_size > 0 &&
                    offset >= 0,
                "перестановка голов значений: некорректные размеры");
  const int64_t heads = key_heads * values_per_key;
  LLM_CHECK_MSG(offset + heads * head_size <= input.dim(axis),
                "перестановка голов значений: " << heads << " голов по "
                                                << head_size << " с "
                                                << offset
                                                << " не умещаются в ось "
                                                << input.dim(axis));
  const Tensor dense = input.contiguous();
  Tensor out = Tensor::uninitialized(dense.shape());
  std::copy(dense.data(), dense.data() + dense.numel(), out.data());
  // Вектор — матрица из одного столбца.
  const int64_t rows = input.dim(0);
  const int64_t columns = input.rank() == 2 ? input.dim(1) : 1;
  for (int64_t key = 0; key < key_heads; ++key) {
    for (int64_t rank = 0; rank < values_per_key; ++rank) {
      const int64_t grouped = key * values_per_key + rank;
      const int64_t tiled = rank * key_heads + key;
      const int64_t from = to_tiled ? grouped : tiled;
      const int64_t to = to_tiled ? tiled : grouped;
      for (int64_t item = 0; item < head_size; ++item) {
        const int64_t source = offset + from * head_size + item;
        const int64_t target = offset + to * head_size + item;
        if (axis == 0) {
          for (int64_t column = 0; column < columns; ++column) {
            out.data()[target * columns + column] =
                dense.data()[source * columns + column];
          }
        } else {
          for (int64_t row = 0; row < rows; ++row) {
            out.data()[row * columns + target] =
                dense.data()[row * columns + source];
          }
        }
      }
    }
  }
  return out;
}

Tensor shifted_tensor(const Tensor& input, float delta) {
  const Tensor dense = input.contiguous();
  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t i = 0; i < dense.numel(); ++i) {
    out.data()[i] = dense.data()[i] + delta;
  }
  return out;
}

Tensor squeeze_conv1d(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 3);
  LLM_CHECK_EQ(input.dim(1), static_cast<int64_t>(1));
  const Tensor dense = input.contiguous();
  Tensor out = Tensor::uninitialized(Shape({input.dim(0), input.dim(2)}));
  std::copy(dense.data(), dense.data() + dense.numel(), out.data());
  return out;
}

Tensor unsqueeze_conv1d(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  const Tensor dense = input.contiguous();
  Tensor out = Tensor::uninitialized(Shape({input.dim(0), 1, input.dim(1)}));
  std::copy(dense.data(), dense.data() + dense.numel(), out.data());
  return out;
}

HfImportReport import_hf_weights(const SafeTensors& file,
                                 const HfConfig& config, nn::Model* model) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& shape = model->config();
  LLM_CHECK_MSG(shape.vocab_size == config.model.vocab_size &&
                    shape.d_model == config.model.d_model &&
                    shape.n_layers == config.model.n_layers &&
                    shape.n_heads == config.model.n_heads &&
                    shape.n_kv_heads == config.model.n_kv_heads &&
                    shape.ffn_hidden == config.model.ffn_hidden &&
                    shape.head_dim() == config.model.head_dim() &&
                    shape.norm == config.model.norm &&
                    shape.ffn == config.model.ffn &&
                    shape.sandwich_norm == config.model.sandwich_norm &&
                    shape.qk_norm == config.model.qk_norm &&
                    shape.attention_bias == config.model.attention_bias &&
                    shape.mlp_bias == config.model.mlp_bias &&
                    shape.rope_scaling == config.model.rope_scaling &&
                    shape.rope_scaling_factor ==
                        config.model.rope_scaling_factor &&
                    shape.rope_scaling_original_max ==
                        config.model.rope_scaling_original_max &&
                    shape.full_attention_interval ==
                        config.model.full_attention_interval &&
                    shape.layer_linear_attention ==
                        config.model.layer_linear_attention &&
                    shape.linear_conv_kernel == config.model.linear_conv_kernel &&
                    shape.linear_key_head_dim ==
                        config.model.linear_key_head_dim &&
                    shape.linear_value_head_dim ==
                        config.model.linear_value_head_dim &&
                    shape.linear_num_key_heads ==
                        config.model.linear_num_key_heads &&
                    shape.linear_num_value_heads ==
                        config.model.linear_num_value_heads &&
                    shape.partial_rope_dim == config.model.partial_rope_dim &&
                    shape.attn_output_gate == config.model.attn_output_gate,
                "модель создана не по тому config.json");

  std::vector<nn::NamedParameter> parameters = model->parameters();
  HfImportReport report;
  std::vector<std::string> used;

  const int64_t head_dim = shape.head_dim();

  // У мультимодальной Gemma 3 текстовая часть лежит под model.language_model.
  std::string prefix = "model.";
  if (file.has("model.language_model.embed_tokens.weight")) {
    prefix = "model.language_model.";
  }
  const auto source_layers = [&prefix](int64_t layer) {
    std::ostringstream out;
    out << prefix << "layers." << layer << ".";
    return out.str();
  };

  // Эмбеддинги: (vocab, hidden) у них, (vocab, d_model) у нас — совпадает.
  // Это единственная матрица, которую не надо транспонировать: она не
  // линейный слой, а таблица строк.
  {
    const std::string name = prefix + "embed_tokens.weight";
    const Tensor table = file.read(name);
    copy_into(table, find_parameter(&parameters, "token_embedding"), name,
              &report.values_copied);
    used.push_back(name);
  }

  for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
    const std::string source = source_layers(layer);
    const std::string target = block_prefix(layer);

    if (shape.has_qwen35_features()) {
      const auto read = [&](const std::string& name) -> Tensor {
        return file.read(source + name);
      };
      const auto copy_file = [&](const std::string& source_name,
                                 const std::string& target_name,
                                 const Tensor& value) {
        const std::string full = source + source_name;
        copy_into(value, find_parameter(&parameters, target + target_name),
                  full, &report.values_copied);
        used.push_back(full);
      };
      const int64_t rope_dim = shape.partial_rope_dim;
      // Qwen3.5 RMSNorm в HF хранит центрированный вес (1 + w), внутренне
      // держим эффективный множитель (1 + w), как в GGUF.
      copy_file("input_layernorm.weight", "attention_norm.weight",
                shifted_tensor(read("input_layernorm.weight"), 1.0f));
      copy_file("post_attention_layernorm.weight", "mlp_norm.weight",
                shifted_tensor(read("post_attention_layernorm.weight"), 1.0f));
      if (shape.layer_is_linear_attention(layer)) {
        const std::string lin = "linear_attn.";
        copy_file(lin + "in_proj_qkv.weight", "linear_attention.qkv.weight",
                  transpose_matrix(read(lin + "in_proj_qkv.weight")));
        copy_file(lin + "in_proj_z.weight", "linear_attention.z.weight",
                  transpose_matrix(read(lin + "in_proj_z.weight")));
        copy_file(lin + "in_proj_a.weight", "linear_attention.alpha.weight",
                  transpose_matrix(read(lin + "in_proj_a.weight")));
        copy_file(lin + "in_proj_b.weight", "linear_attention.beta.weight",
                  transpose_matrix(read(lin + "in_proj_b.weight")));
        copy_file(lin + "out_proj.weight", "linear_attention.out.weight",
                  transpose_matrix(read(lin + "out_proj.weight")));
        copy_file(lin + "conv1d.weight", "linear_attention.conv1d.weight",
                  squeeze_conv1d(read(lin + "conv1d.weight")));
        copy_file(lin + "dt_bias", "linear_attention.dt_bias",
                  read(lin + "dt_bias"));
        copy_file(lin + "A_log", "linear_attention.a_log",
                  read(lin + "A_log"));
        copy_file(lin + "norm.weight", "linear_attention.norm.weight",
                  read(lin + "norm.weight"));
      } else {
        const std::string att = "self_attn.";
        copy_file(att + "q_proj.weight", "attention.query.weight",
                  transpose_matrix(qwen35_halves_to_pairs(
                      read(att + "q_proj.weight"), shape.n_heads, head_dim,
                      rope_dim, shape.attn_output_gate)));
        copy_file(att + "k_proj.weight", "attention.key.weight",
                  transpose_matrix(qwen35_halves_to_pairs(
                      read(att + "k_proj.weight"), shape.n_kv_heads, head_dim,
                      rope_dim, false)));
        copy_file(att + "v_proj.weight", "attention.value.weight",
                  transpose_matrix(read(att + "v_proj.weight")));
        copy_file(att + "o_proj.weight", "attention.output.weight",
                  transpose_matrix(read(att + "o_proj.weight")));
        copy_file(att + "q_norm.weight", "attention.query_norm",
                  shifted_tensor(qwen35_halves_to_pairs_vector(
                                     read(att + "q_norm.weight"), head_dim,
                                     rope_dim),
                                 1.0f));
        copy_file(att + "k_norm.weight", "attention.key_norm",
                  shifted_tensor(qwen35_halves_to_pairs_vector(
                                     read(att + "k_norm.weight"), head_dim,
                                     rope_dim),
                                 1.0f));
      }
      copy_file("mlp.gate_proj.weight", "mlp.gate.weight",
                transpose_matrix(read("mlp.gate_proj.weight")));
      copy_file("mlp.up_proj.weight", "mlp.up.weight",
                transpose_matrix(read("mlp.up_proj.weight")));
      copy_file("mlp.down_proj.weight", "mlp.down.weight",
                transpose_matrix(read("mlp.down_proj.weight")));
      continue;
    }

    const auto copy_norm = [&](const std::string& source_name,
                               const std::string& target_name) {
      const std::string full = source + source_name;
      const Tensor value = file.read(full);
      copy_into(value, find_parameter(&parameters, target + target_name), full,
                &report.values_copied);
      used.push_back(full);
    };

    copy_norm("input_layernorm.weight", "attention_norm.weight");
    if (shape.sandwich_norm) {
      copy_norm("post_attention_layernorm.weight",
                "post_attention_norm.weight");
      copy_norm("pre_feedforward_layernorm.weight", "mlp_norm.weight");
      copy_norm("post_feedforward_layernorm.weight", "post_mlp_norm.weight");
    } else {
      copy_norm("post_attention_layernorm.weight", "mlp_norm.weight");
    }

    // Запросы и ключи: перестановка каналов, потом транспонирование.
    // Порядок важен — перестановка описана в терминах строк исходной
    // матрицы, то есть выходных каналов.
    {
      const std::string full = source + "self_attn.q_proj.weight";
      const Tensor query = file.read(full);
      copy_into(
          transpose_matrix(halves_to_pairs(query, shape.n_heads, head_dim)),
          find_parameter(&parameters, target + "attention.query.weight"), full,
          &report.values_copied);
      used.push_back(full);
    }
    {
      const std::string full = source + "self_attn.k_proj.weight";
      const Tensor key = file.read(full);
      copy_into(
          transpose_matrix(halves_to_pairs(key, shape.n_kv_heads, head_dim)),
          find_parameter(&parameters, target + "attention.key.weight"), full,
          &report.values_copied);
      used.push_back(full);
    }

    // Bias проекций Qwen2/Qwen2.5: у q и k каналы выхода переставляются той
    // же перестановкой половинок по головам, что и строки матриц; у v
    // перестановки нет (значения не вращаются).
    if (shape.attention_bias) {
      {
        const std::string full = source + "self_attn.q_proj.bias";
        const Tensor bias = file.read(full);
        copy_into(halves_to_pairs_heads(bias, shape.n_heads, head_dim),
                  find_parameter(&parameters, target + "attention.query.bias"),
                  full, &report.values_copied);
        used.push_back(full);
      }
      if (shape.layer_has_kv(layer)) {
        {
          const std::string full = source + "self_attn.k_proj.bias";
          const Tensor bias = file.read(full);
          copy_into(halves_to_pairs_heads(bias, shape.n_kv_heads, head_dim),
                    find_parameter(&parameters, target + "attention.key.bias"),
                    full, &report.values_copied);
          used.push_back(full);
        }
        {
          const std::string full = source + "self_attn.v_proj.bias";
          const Tensor bias = file.read(full);
          copy_into(
              bias,
              find_parameter(&parameters, target + "attention.value.bias"),
              full, &report.values_copied);
          used.push_back(full);
        }
      }
    }

    // QK-норма Gemma 3: вектор каналов головы переставляется той же
    // перестановкой, что и веса запросов/ключей, иначе нормализованные
    // значения не совпадут с эталоном.
    if (shape.qk_norm) {
      const std::string q_name = source + "self_attn.q_norm.weight";
      const Tensor q_norm = file.read(q_name);
      copy_into(halves_to_pairs_vector(q_norm, head_dim),
                find_parameter(&parameters, target + "attention.query_norm"),
                q_name, &report.values_copied);
      used.push_back(q_name);

      const std::string k_name = source + "self_attn.k_norm.weight";
      const Tensor k_norm = file.read(k_name);
      copy_into(halves_to_pairs_vector(k_norm, head_dim),
                find_parameter(&parameters, target + "attention.key_norm"),
                k_name, &report.values_copied);
      used.push_back(k_name);
    }

    // Значения и выходная проекция не вращаются — только транспонирование.
    const std::string plain[3][2] = {
        {source + "self_attn.v_proj.weight", target + "attention.value.weight"},
        {source + "self_attn.o_proj.weight",
         target + "attention.output.weight"},
        {source + "mlp.down_proj.weight", target + "mlp.down.weight"},
    };
    const std::string more[2][2] = {
        {source + "mlp.gate_proj.weight", target + "mlp.gate.weight"},
        {source + "mlp.up_proj.weight", target + "mlp.up.weight"},
    };
    for (int i = 0; i < 3; ++i) {
      const Tensor value = file.read(plain[i][0]);
      copy_into(transpose_matrix(value),
                find_parameter(&parameters, plain[i][1]), plain[i][0],
                &report.values_copied);
      used.push_back(plain[i][0]);
    }
    for (int i = 0; i < 2; ++i) {
      const Tensor value = file.read(more[i][0]);
      copy_into(transpose_matrix(value),
                find_parameter(&parameters, more[i][1]), more[i][0],
                &report.values_copied);
      used.push_back(more[i][0]);
    }
    if (shape.mlp_bias) {
      const std::string bias_names[3][2] = {
          {source + "mlp.gate_proj.bias", target + "mlp.gate.bias"},
          {source + "mlp.up_proj.bias", target + "mlp.up.bias"},
          {source + "mlp.down_proj.bias", target + "mlp.down.bias"},
      };
      for (int i = 0; i < 3; ++i) {
        const Tensor value = file.read(bias_names[i][0]);
        copy_into(value, find_parameter(&parameters, bias_names[i][1]),
                  bias_names[i][0], &report.values_copied);
        used.push_back(bias_names[i][0]);
      }
    }
  }

  {
    const std::string name = prefix + "norm.weight";
    const Tensor value = shape.has_qwen35_features()
                             ? shifted_tensor(file.read(name), 1.0f)
                             : file.read(name);
    copy_into(value, find_parameter(&parameters, "final_norm.weight"), name,
              &report.values_copied);
    used.push_back(name);
  }

  if (!config.tie_embeddings) {
    const Tensor value = file.read("lm_head.weight");
    copy_into(transpose_matrix(value),
              find_parameter(&parameters, "lm_head.weight"), "lm_head.weight",
              &report.values_copied);
    used.push_back("lm_head.weight");
  }

  report.tensors_used = static_cast<int64_t>(used.size());

  // Чего не тронули. Обычно это lm_head.weight у модели со связанными
  // эмбеддингами, записанный на всякий случай, либо rotary_emb.inv_freq —
  // таблица частот, которую мы считаем сами. Всё прочее означает, что в
  // модели есть что-то, чего мы не заметили, и об этом надо знать.
  const std::vector<std::string> all = file.names();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (std::find(used.begin(), used.end(), all[i]) == used.end()) {
      report.unused.push_back(all[i]);
    }
  }
  return report;
}

std::vector<NamedTensor> export_hf_weights(nn::Model* model) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& shape = model->config();
  LLM_CHECK_MSG(!shape.uses_unexportable_attention(),
                "выходной гейт внимания и скалярный частичный RoPE без "
                "раскладки Qwen3.5 в HF не записываются");
  if (shape.has_qwen35_features()) {
    std::vector<nn::NamedParameter> parameters = model->parameters();
    auto take = [&parameters](const std::string& name) -> Tensor {
      for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].name == name) {
          return parameters[i].value->value();
        }
      }
      LLM_CHECK_MSG(false, "в модели нет параметра " << name);
      return Tensor();
    };
    std::vector<NamedTensor> out;
    const auto emit = [&out](const std::string& name, Tensor value) {
      NamedTensor tensor;
      tensor.name = name;
      tensor.value = std::move(value);
      out.push_back(tensor);
    };
    const std::string prefix = "model.language_model.";
    const int64_t head_dim = shape.head_dim();
    const int64_t rope_dim = shape.partial_rope_dim;
    emit(prefix + "embed_tokens.weight", take("token_embedding").contiguous());
    for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
      const std::string destination =
          prefix + "layers." + std::to_string(layer) + ".";
      const std::string source = block_prefix(layer);
      emit(destination + "input_layernorm.weight",
           shifted_tensor(take(source + "attention_norm.weight"), -1.0f));
      emit(destination + "post_attention_layernorm.weight",
           shifted_tensor(take(source + "mlp_norm.weight"), -1.0f));
      if (shape.layer_is_linear_attention(layer)) {
        const std::string lin = source + "linear_attention.";
        emit(destination + "linear_attn.in_proj_qkv.weight",
             transpose_matrix(take(lin + "qkv.weight")));
        emit(destination + "linear_attn.in_proj_z.weight",
             transpose_matrix(take(lin + "z.weight")));
        emit(destination + "linear_attn.in_proj_a.weight",
             transpose_matrix(take(lin + "alpha.weight")));
        emit(destination + "linear_attn.in_proj_b.weight",
             transpose_matrix(take(lin + "beta.weight")));
        emit(destination + "linear_attn.out_proj.weight",
             transpose_matrix(take(lin + "out.weight")));
        emit(destination + "linear_attn.conv1d.weight",
             unsqueeze_conv1d(take(lin + "conv1d.weight")));
        emit(destination + "linear_attn.dt_bias", take(lin + "dt_bias").contiguous());
        emit(destination + "linear_attn.A_log", take(lin + "a_log").contiguous());
        emit(destination + "linear_attn.norm.weight",
             take(lin + "norm.weight").contiguous());
      } else {
        const std::string att = source + "attention.";
        emit(destination + "self_attn.q_proj.weight",
             qwen35_pairs_to_halves(
                 transpose_matrix(take(att + "query.weight")), shape.n_heads,
                 head_dim, rope_dim, shape.attn_output_gate));
        emit(destination + "self_attn.k_proj.weight",
             qwen35_pairs_to_halves(
                 transpose_matrix(take(att + "key.weight")), shape.n_kv_heads,
                 head_dim, rope_dim, false));
        emit(destination + "self_attn.v_proj.weight",
             transpose_matrix(take(att + "value.weight")));
        emit(destination + "self_attn.o_proj.weight",
             transpose_matrix(take(att + "output.weight")));
        emit(destination + "self_attn.q_norm.weight",
             shifted_tensor(qwen35_pairs_to_halves_vector(
                                take(att + "query_norm"), head_dim, rope_dim),
                            -1.0f));
        emit(destination + "self_attn.k_norm.weight",
             shifted_tensor(qwen35_pairs_to_halves_vector(
                                take(att + "key_norm"), head_dim, rope_dim),
                            -1.0f));
      }
      emit(destination + "mlp.gate_proj.weight",
           transpose_matrix(take(source + "mlp.gate.weight")));
      emit(destination + "mlp.up_proj.weight",
           transpose_matrix(take(source + "mlp.up.weight")));
      emit(destination + "mlp.down_proj.weight",
           transpose_matrix(take(source + "mlp.down.weight")));
    }
    emit(prefix + "norm.weight",
         shifted_tensor(take("final_norm.weight"), -1.0f));
    if (!shape.tie_embeddings) {
      emit("lm_head.weight", transpose_matrix(take("lm_head.weight")));
    }
    return out;
  }
  // У Gemma 4 есть тензоры, которых раскладка Gemma 1-3 не знает (PLE, vnorm,
  // множители слоёв, общий KV, свои размеры голов). Без этой проверки экспорт
  // молча записал бы неполный набор весов.
  // Для пресета Gemma 4 отказывала и прежняя проверка форм, но llama_like не
  // смотрел на эти поля: Llama с множителями слоёв проходила бы насквозь.
  LLM_CHECK_MSG(!shape.has_gemma4_features(),
                "запись Gemma 4 в раскладку HuggingFace не поддержана");
  LLM_CHECK_MSG(!shape.uses_experimental_modules(),
                "исследовательские модули (memory, segment, phasor, hyper, "
                "branch, register) в раскладку HuggingFace не записываются");
  const bool gemma_like = shape.norm == nn::NormKind::kGemmaRmsNorm;
  const bool qwen3_like =
      shape.norm == nn::NormKind::kRmsNorm &&
      shape.position == nn::PositionKind::kRope &&
      shape.ffn == nn::FfnKind::kSwiGlu && !shape.post_norm &&
      shape.qk_norm && !shape.attention_bias && !shape.scale_embeddings &&
      !shape.sandwich_norm && shape.attn_logit_softcapping == 0.0f &&
      shape.final_logit_softcapping == 0.0f && shape.sliding_window == 0 &&
      shape.sliding_window_pattern == 0 && shape.rope_local_theta == 0.0f &&
      shape.attn_scale_scalar == 0.0f && !shape.has_gemma4_features();
  const bool qwen2_like =
      shape.norm == nn::NormKind::kRmsNorm &&
      shape.position == nn::PositionKind::kRope &&
      shape.ffn == nn::FfnKind::kSwiGlu && !shape.post_norm &&
      !shape.qk_norm && shape.attention_bias && !shape.scale_embeddings &&
      !shape.sandwich_norm && shape.attn_logit_softcapping == 0.0f &&
      shape.final_logit_softcapping == 0.0f &&
      shape.sliding_window_pattern == 0 && shape.rope_local_theta == 0.0f &&
      shape.attn_scale_scalar == 0.0f && !shape.has_gemma4_features();
  const bool llama_like =
      shape.norm == nn::NormKind::kRmsNorm &&
      shape.position == nn::PositionKind::kRope &&
      shape.ffn == nn::FfnKind::kSwiGlu && !shape.post_norm &&
      !shape.qk_norm && !shape.attention_bias && shape.head_dim_override == 0 &&
      !shape.scale_embeddings && !shape.sandwich_norm &&
      shape.attn_logit_softcapping == 0.0f &&
      shape.final_logit_softcapping == 0.0f && shape.sliding_window == 0 &&
      shape.sliding_window_pattern == 0 && shape.rope_local_theta == 0.0f &&
      shape.attn_scale_scalar == 0.0f;
  LLM_CHECK_MSG(gemma_like || llama_like || qwen2_like || qwen3_like,
                "в раскладке HuggingFace записываются модели Llama, "
                "Qwen2/Qwen2.5, Qwen3 и Gemma без наших дополнительных "
                "развилок");

  std::vector<nn::NamedParameter> parameters = model->parameters();
  const int64_t head_dim = shape.head_dim();
  std::vector<NamedTensor> out;

  auto take = [&parameters](const std::string& name) -> Tensor {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      if (parameters[i].name == name) {
        return parameters[i].value->value();
      }
    }
    LLM_CHECK_MSG(false, "в модели нет параметра " << name);
    return Tensor();
  };

  NamedTensor embedding;
  embedding.name = "model.embed_tokens.weight";
  embedding.value = take("token_embedding").contiguous();
  out.push_back(embedding);

  for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
    const std::string destination = layer_prefix(layer);
    const std::string source = block_prefix(layer);

    NamedTensor input_norm;
    input_norm.name = destination + "input_layernorm.weight";
    input_norm.value = take(source + "attention_norm.weight").contiguous();
    out.push_back(input_norm);

    NamedTensor query;
    query.name = destination + "self_attn.q_proj.weight";
    query.value = pairs_to_halves(
        transpose_matrix(take(source + "attention.query.weight")),
        shape.n_heads, head_dim);
    out.push_back(query);

    NamedTensor key;
    key.name = destination + "self_attn.k_proj.weight";
    key.value =
        pairs_to_halves(transpose_matrix(take(source + "attention.key.weight")),
                        shape.n_kv_heads, head_dim);
    out.push_back(key);

    if (shape.attention_bias) {
      NamedTensor q_bias;
      q_bias.name = destination + "self_attn.q_proj.bias";
      q_bias.value = pairs_to_halves_heads(
          take(source + "attention.query.bias").contiguous(), shape.n_heads,
          head_dim);
      out.push_back(q_bias);

      if (shape.layer_has_kv(layer)) {
        NamedTensor k_bias;
        k_bias.name = destination + "self_attn.k_proj.bias";
        k_bias.value = pairs_to_halves_heads(
            take(source + "attention.key.bias").contiguous(), shape.n_kv_heads,
            head_dim);
        out.push_back(k_bias);
      }
    }

    if (shape.qk_norm) {
      NamedTensor q_norm;
      q_norm.name = destination + "self_attn.q_norm.weight";
      q_norm.value = pairs_to_halves_vector(
          take(source + "attention.query_norm"), head_dim);
      out.push_back(q_norm);

      NamedTensor k_norm;
      k_norm.name = destination + "self_attn.k_norm.weight";
      k_norm.value = pairs_to_halves_vector(
          take(source + "attention.key_norm"), head_dim);
      out.push_back(k_norm);
    }

    NamedTensor value;
    value.name = destination + "self_attn.v_proj.weight";
    value.value = transpose_matrix(take(source + "attention.value.weight"));
    out.push_back(value);

    if (shape.attention_bias && shape.layer_has_kv(layer)) {
      NamedTensor v_bias;
      v_bias.name = destination + "self_attn.v_proj.bias";
      v_bias.value = take(source + "attention.value.bias").contiguous();
      out.push_back(v_bias);
    }

    NamedTensor output;
    output.name = destination + "self_attn.o_proj.weight";
    output.value = transpose_matrix(take(source + "attention.output.weight"));
    out.push_back(output);

    if (shape.sandwich_norm) {
      NamedTensor post_attention;
      post_attention.name = destination + "post_attention_layernorm.weight";
      post_attention.value =
          take(source + "post_attention_norm.weight").contiguous();
      out.push_back(post_attention);

      NamedTensor pre_ffn;
      pre_ffn.name = destination + "pre_feedforward_layernorm.weight";
      pre_ffn.value = take(source + "mlp_norm.weight").contiguous();
      out.push_back(pre_ffn);

      NamedTensor post_ffn;
      post_ffn.name = destination + "post_feedforward_layernorm.weight";
      post_ffn.value = take(source + "post_mlp_norm.weight").contiguous();
      out.push_back(post_ffn);
    } else {
      NamedTensor post_norm;
      post_norm.name = destination + "post_attention_layernorm.weight";
      post_norm.value = take(source + "mlp_norm.weight").contiguous();
      out.push_back(post_norm);
    }

    NamedTensor gate;
    gate.name = destination + "mlp.gate_proj.weight";
    gate.value = transpose_matrix(take(source + "mlp.gate.weight"));
    out.push_back(gate);

    NamedTensor up;
    up.name = destination + "mlp.up_proj.weight";
    up.value = transpose_matrix(take(source + "mlp.up.weight"));
    out.push_back(up);

    NamedTensor down;
    down.name = destination + "mlp.down_proj.weight";
    down.value = transpose_matrix(take(source + "mlp.down.weight"));
    out.push_back(down);

    if (shape.mlp_bias) {
      NamedTensor gate_bias;
      gate_bias.name = destination + "mlp.gate_proj.bias";
      gate_bias.value = take(source + "mlp.gate.bias").contiguous();
      out.push_back(gate_bias);

      NamedTensor up_bias;
      up_bias.name = destination + "mlp.up_proj.bias";
      up_bias.value = take(source + "mlp.up.bias").contiguous();
      out.push_back(up_bias);

      NamedTensor down_bias;
      down_bias.name = destination + "mlp.down_proj.bias";
      down_bias.value = take(source + "mlp.down.bias").contiguous();
      out.push_back(down_bias);
    }
  }

  NamedTensor final_norm;
  final_norm.name = "model.norm.weight";
  final_norm.value = take("final_norm.weight").contiguous();
  out.push_back(final_norm);

  if (!shape.tie_embeddings) {
    NamedTensor head;
    head.name = "lm_head.weight";
    head.value = transpose_matrix(take("lm_head.weight"));
    out.push_back(head);
  }
  return out;
}

namespace {

std::string rope_scaling_json(const nn::ModelConfig& config) {
  using Kind = nn::ModelConfig::RopeScalingKind;
  if (config.rope_scaling == Kind::kNone) {
    return "null";
  }
  std::ostringstream out;
  out << std::setprecision(9);
  if (config.rope_scaling == Kind::kLinear) {
    out << "{\"rope_type\": \"linear\", \"factor\": "
        << config.rope_scaling_factor << "}";
  } else if (config.rope_scaling == Kind::kYarn) {
    out << "{\"rope_type\": \"yarn\", \"factor\": "
        << config.rope_scaling_factor
        << ", \"original_max_position_embeddings\": "
        << config.rope_scaling_original_max
        << ", \"beta_fast\": " << config.rope_beta_fast
        << ", \"beta_slow\": " << config.rope_beta_slow
        << ", \"attention_factor\": " << config.rope_attention_factor << "}";
  } else {
    out << "{\"rope_type\": \"llama3\", \"factor\": "
        << config.rope_scaling_factor
        << ", \"low_freq_factor\": " << config.rope_low_freq_factor
        << ", \"high_freq_factor\": " << config.rope_high_freq_factor
        << ", \"original_max_position_embeddings\": "
        << config.rope_scaling_original_max << "}";
  }
  return out.str();
}

// HF Qwen2 умеет только суффикс локальных слоёв [max_window_layers, n).
int64_t qwen2_sliding_boundary(const nn::ModelConfig& config) {
  if (config.sliding_window <= 0) {
    return config.n_layers;
  }
  int64_t boundary = config.n_layers;
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    if (config.layer_is_sliding(layer)) {
      boundary = layer;
      break;
    }
  }
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const bool expected = layer >= boundary;
    LLM_CHECK_MSG(config.layer_is_sliding(layer) == expected,
                  "Qwen2 в HF: скользящее окно должно быть у суффикса слоёв "
                  "[max_window_layers, n_layers)");
  }
  return boundary;
}

}  // namespace

std::string hf_config_json(const nn::ModelConfig& config) {
  LLM_CHECK_MSG(!config.uses_unexportable_attention(),
                "выходной гейт внимания и скалярный частичный RoPE без "
                "раскладки Qwen3.5 в HF config.json не записываются");
  if (config.has_qwen35_features()) {
    std::ostringstream out;
    out << std::setprecision(9);
    const double partial_factor =
        config.partial_rope_dim > 0
            ? static_cast<double>(config.partial_rope_dim) /
                  static_cast<double>(config.head_dim())
            : 1.0;
    out << "{\n";
    out << "  \"architectures\": [\"Qwen3_5ForConditionalGeneration\"],\n";
    out << "  \"model_type\": \"qwen3_5\",\n";
    out << "  \"tie_word_embeddings\": "
        << (config.tie_embeddings ? "true" : "false") << ",\n";
    out << "  \"text_config\": {\n";
    out << "    \"attention_bias\": "
        << (config.attention_bias ? "true" : "false") << ",\n";
    out << "    \"attention_dropout\": 0.0,\n";
    out << "    \"attn_output_gate\": "
        << (config.attn_output_gate ? "true" : "false") << ",\n";
    out << "    \"dtype\": \"float32\",\n";
    out << "    \"full_attention_interval\": "
        << config.full_attention_interval << ",\n";
    out << "    \"head_dim\": " << config.head_dim() << ",\n";
    out << "    \"hidden_act\": \"silu\",\n";
    out << "    \"hidden_size\": " << config.d_model << ",\n";
    out << "    \"intermediate_size\": " << config.ffn_hidden << ",\n";
    out << "    \"layer_types\": [";
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      if (layer > 0) {
        out << ", ";
      }
      out << "\""
          << (config.layer_is_linear_attention(layer) ? "linear_attention"
                                                      : "full_attention")
          << "\"";
    }
    out << "],\n";
    out << "    \"linear_conv_kernel_dim\": " << config.linear_conv_kernel
        << ",\n";
    out << "    \"linear_key_head_dim\": " << config.linear_key_head_dim
        << ",\n";
    out << "    \"linear_num_key_heads\": " << config.linear_num_key_heads
        << ",\n";
    out << "    \"linear_num_value_heads\": " << config.linear_num_value_heads
        << ",\n";
    out << "    \"linear_value_head_dim\": " << config.linear_value_head_dim
        << ",\n";
    out << "    \"max_position_embeddings\": " << config.max_seq_len << ",\n";
    out << "    \"mlp_only_layers\": [],\n";
    out << "    \"model_type\": \"qwen3_5_text\",\n";
    out << "    \"num_attention_heads\": " << config.n_heads << ",\n";
    out << "    \"num_hidden_layers\": " << config.n_layers << ",\n";
    out << "    \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
    out << "    \"rms_norm_eps\": " << config.norm_eps << ",\n";
    out << "    \"rope_parameters\": {\n";
    out << "      \"mrope_interleaved\": true,\n";
    out << "      \"mrope_section\": [11, 11, 10],\n";
    out << "      \"partial_rotary_factor\": " << partial_factor << ",\n";
    out << "      \"rope_type\": \"default\",\n";
    out << "      \"rope_theta\": " << config.rope_theta << "\n";
    out << "    },\n";
    out << "    \"tie_word_embeddings\": "
        << (config.tie_embeddings ? "true" : "false") << ",\n";
    out << "    \"use_cache\": true,\n";
    out << "    \"vocab_size\": " << config.vocab_size << "\n";
    out << "  }\n";
    out << "}\n";
    return out.str();
  }
  const bool gemma = config.norm == nn::NormKind::kGemmaRmsNorm;
  const bool gemma3 = gemma && config.qk_norm;
  const bool gemma2 = gemma && config.sandwich_norm && !config.qk_norm;
  const bool qwen3 = !gemma && config.qk_norm;
  const bool qwen2 = !gemma && !config.qk_norm && config.attention_bias;
  std::ostringstream out;
  out << "{\n";
  if (qwen2) {
    const int64_t max_window_layers = qwen2_sliding_boundary(config);
    const bool use_sliding =
        config.sliding_window > 0 && max_window_layers < config.n_layers;
    out << "  \"architectures\": [\"Qwen2ForCausalLM\"],\n";
    out << "  \"attention_bias\": true,\n";
    out << "  \"attention_dropout\": 0.0,\n";
    out << "  \"bos_token_id\": 151643,\n";
    out << "  \"eos_token_id\": 151645,\n";
    if (config.head_dim_override > 0) {
      out << "  \"head_dim\": " << config.head_dim() << ",\n";
    }
    out << "  \"hidden_act\": \"silu\",\n";
    out << "  \"hidden_size\": " << config.d_model << ",\n";
    out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
    out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
    out << "  \"max_window_layers\": "
        << (use_sliding ? max_window_layers : config.n_layers) << ",\n";
    out << "  \"mlp_bias\": " << (config.mlp_bias ? "true" : "false") << ",\n";
    out << "  \"model_type\": \"qwen2\",\n";
    out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
    out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
    out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
    out << "  \"rms_norm_eps\": " << config.norm_eps << ",\n";
    out << "  \"rope_scaling\": " << rope_scaling_json(config) << ",\n";
    out << "  \"rope_theta\": " << config.rope_theta << ",\n";
    out << "  \"sliding_window\": "
        << (use_sliding ? std::to_string(config.sliding_window)
                        : std::string("null"))
        << ",\n";
    out << "  \"tie_word_embeddings\": "
        << (config.tie_embeddings ? "true" : "false") << ",\n";
    out << "  \"use_cache\": true,\n";
    out << "  \"use_sliding_window\": " << (use_sliding ? "true" : "false")
        << ",\n";
    out << "  \"vocab_size\": " << config.vocab_size << "\n";
    out << "}\n";
    return out.str();
  }
  if (qwen3) {
    out << "  \"architectures\": [\"Qwen3ForCausalLM\"],\n";
    out << "  \"attention_bias\": false,\n";
    out << "  \"attention_dropout\": 0.0,\n";
    out << "  \"bos_token_id\": 151643,\n";
    out << "  \"eos_token_id\": 151645,\n";
    out << "  \"head_dim\": " << config.head_dim() << ",\n";
    out << "  \"hidden_act\": \"silu\",\n";
    out << "  \"hidden_size\": " << config.d_model << ",\n";
    out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
    out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
    out << "  \"max_window_layers\": " << config.n_layers << ",\n";
    out << "  \"mlp_bias\": " << (config.mlp_bias ? "true" : "false") << ",\n";
    out << "  \"model_type\": \"qwen3\",\n";
    out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
    out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
    out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
    out << "  \"rms_norm_eps\": " << config.norm_eps << ",\n";
    out << "  \"rope_scaling\": " << rope_scaling_json(config) << ",\n";
    out << "  \"rope_theta\": " << config.rope_theta << ",\n";
    out << "  \"sliding_window\": null,\n";
    out << "  \"tie_word_embeddings\": "
        << (config.tie_embeddings ? "true" : "false") << ",\n";
    out << "  \"use_cache\": true,\n";
    out << "  \"use_sliding_window\": false,\n";
    out << "  \"vocab_size\": " << config.vocab_size << "\n";
    out << "}\n";
    return out.str();
  }
  if (!gemma) {
    out << "  \"architectures\": [\"LlamaForCausalLM\"],\n";
    out << "  \"attention_bias\": false,\n";
    out << "  \"hidden_act\": \"silu\",\n";
    out << "  \"hidden_size\": " << config.d_model << ",\n";
    out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
    out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
    out << "  \"mlp_bias\": " << (config.mlp_bias ? "true" : "false") << ",\n";
    out << "  \"model_type\": \"llama\",\n";
    out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
    out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
    out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
    out << "  \"rms_norm_eps\": " << config.norm_eps << ",\n";
    out << "  \"rope_scaling\": " << rope_scaling_json(config) << ",\n";
    out << "  \"rope_theta\": " << config.rope_theta << ",\n";
    out << "  \"tie_word_embeddings\": "
        << (config.tie_embeddings ? "true" : "false") << ",\n";
    out << "  \"vocab_size\": " << config.vocab_size << "\n";
    out << "}\n";
    return out.str();
  }

  const char* architecture = gemma3   ? "Gemma3ForCausalLM"
                             : gemma2 ? "Gemma2ForCausalLM"
                                      : "GemmaForCausalLM";
  const char* model_type = gemma3 ? "gemma3_text" : (gemma2 ? "gemma2" : "gemma");
  out << "  \"architectures\": [\"" << architecture << "\"],\n";
  out << "  \"attention_bias\": false,\n";
  out << "  \"attention_dropout\": 0.0,\n";
  out << "  \"bos_token_id\": 2,\n";
  out << "  \"eos_token_id\": 1,\n";
  out << "  \"pad_token_id\": 0,\n";
  out << "  \"head_dim\": " << config.head_dim() << ",\n";
  out << "  \"hidden_activation\": \"gelu_pytorch_tanh\",\n";
  out << "  \"hidden_size\": " << config.d_model << ",\n";
  out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
  out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
  out << "  \"model_type\": \"" << model_type << "\",\n";
  out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
  out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
  out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
  out << "  \"rms_norm_eps\": " << config.norm_eps << ",\n";
  out << "  \"rope_theta\": " << config.rope_theta << ",\n";
  out << "  \"rope_scaling\": " << rope_scaling_json(config) << ",\n";
  out << "  \"tie_word_embeddings\": "
      << (config.tie_embeddings ? "true" : "false") << ",\n";
  out << "  \"use_cache\": true,\n";
  out << "  \"vocab_size\": " << config.vocab_size;
  if (gemma2 || gemma3) {
    out << ",\n  \"query_pre_attn_scalar\": " << config.attn_scale_scalar;
    out << ",\n  \"attn_logit_softcapping\": ";
    if (config.attn_logit_softcapping > 0.0f) {
      out << config.attn_logit_softcapping;
    } else {
      out << "null";
    }
    out << ",\n  \"final_logit_softcapping\": ";
    if (config.final_logit_softcapping > 0.0f) {
      out << config.final_logit_softcapping;
    } else {
      out << "null";
    }
    out << ",\n  \"sliding_window\": ";
    if (config.sliding_window > 0) {
      out << config.sliding_window;
    } else {
      out << "null";
    }
    if (config.sliding_window_pattern > 0) {
      out << ",\n  \"sliding_window_pattern\": "
          << config.sliding_window_pattern;
    }
  }
  if (gemma3) {
    out << ",\n  \"rope_local_base_freq\": " << config.rope_local_theta;
    out << ",\n  \"use_bidirectional_attention\": false";
  }
  out << "\n}\n";
  return out.str();
}

void write_safetensors(const std::string& path,
                       const std::vector<NamedTensor>& tensors) {
  std::ostringstream header;
  header << "{";
  uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& value = tensors[i].value;
    if (i != 0) {
      header << ",";
    }
    header << "\"" << tensors[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (int axis = 0; axis < value.rank(); ++axis) {
      header << (axis == 0 ? "" : ",") << value.dim(axis);
    }
    const uint64_t bytes = static_cast<uint64_t>(value.numel()) * 4;
    header << "],\"data_offsets\":[" << offset << "," << offset + bytes << "]}";
    offset += bytes;
  }
  header << "}";

  const std::string header_text = header.str();
  std::ofstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось создать " << path);

  const uint64_t length = header_text.size();
  char bytes[8];
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<char>((length >> (8 * i)) & 0xFFu);
  }
  file.write(bytes, 8);
  file.write(header_text.data(),
             static_cast<std::streamsize>(header_text.size()));

  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor dense = tensors[i].value.contiguous();
    file.write(reinterpret_cast<const char*>(dense.data()),
               static_cast<std::streamsize>(dense.numel() * sizeof(float)));
  }
  LLM_CHECK_MSG(file.good(), "запись " << path << " не удалась");
}

}  // namespace serialize
}  // namespace llm
