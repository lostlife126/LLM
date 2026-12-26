// 70_spectral_ppmi_init: загрузка внешней инициализации tied token-эмбеддинга.
//
// Файл — плоский float32 little-endian row-major формы (vocab_size, dim).
// Загрузка заменяет только таблицу token_embedding_ (tied-матрицу), остальные
// параметры модели остаются инициализированными от seed. При выключенном env
// ничего не вызывается и init совпадает с baseline бит-в-бит.

#ifndef LLM_NN_EMB_INIT_H_
#define LLM_NN_EMB_INIT_H_

#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace nn {

class Model;

struct EmbInitStats {
  std::string path;
  int64_t vocab_size = 0;
  int64_t dim = 0;
  int64_t zero_rows = 0;
  double rms = 0.0;
  double rms_file = 0.0;
  double rms_seed = 0.0;
  double mean_row_norm = 0.0;
  double min_row_norm = 0.0;
  double max_row_norm = 0.0;
  double cosine_with_seed = 0.0;
  double blend = 1.0;
  bool finite = true;
};

// Читает файл инициализации, проверяет точный размер (vocab_size*dim*4 байт) и
// конечность всех значений. При ошибке бросает CheckFailure с явным текстом.
std::vector<float> load_emb_init_file(const std::string& path,
                                      int64_t vocab_size, int64_t dim);

// Загружает файл и перезаписывает token_embedding_ модели. Поддерживается
// только нефакторизованная таблица формы (vocab_size, d_model). При
// tie_embeddings=false та же матрица применяется и к lm_head (96_a1).
// LLM_EMB_INIT_BLEND (0..1, по умолчанию 1.0): W = alpha*file +
// (1-alpha)*seed_scaled, где seed отмасштабирован к RMS файла.
void apply_emb_init_from_file(Model* model, const std::string& path,
                              EmbInitStats* stats);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_EMB_INIT_H_
