// Перенос весов HuggingFace Llama в нашу модель.
//
// Архитектура та же, и именно поэтому опасно. Расхождения здесь не в том, что
// чего-то нет, а в том, что одно и то же записано иначе, — и каждое из них
// даёт работающую модель с неправильными ответами.
//
// Расхождение первое: ориентация матриц. torch.nn.Linear(in, out) хранит вес
// как (out, in) и считает x @ W.T. Мы храним (in, out) и считаем x @ W. Значит
// каждую матрицу нужно транспонировать. Ошибиться нельзя: при in == out
// (а так у проекций внимания) форма совпадёт и проверка размеров смолчит.
//
// Расхождение второе, тонкое: раскладка каналов для RoPE. Мы вращаем соседние
// пары — каналы (0,1), (2,3), ... Реализация Llama в transformers вращает
// половинки: канал j в паре с каналом j + head_dim/2. Частоты в обеих те же
// самые, различается только то, какие каналы считаются парой. Отсюда
// перестановка: наш канал 2i берёт их канал i, наш 2i+1 — их i + head_dim/2.
//
// Перестановка применяется только к запросам и ключам: значения не вращаются,
// а выходная проекция работает уже с результатом внимания. И применяется она
// внутри каждой головы отдельно — головы лежат в матрице подряд.
//
// Проверить это рассуждение можно, не имея чужих весов: наша же модель
// записывается в чужом формате со всеми преобразованиями, читается обратно и
// обязана дать те же логиты до последнего бита. Круговая проверка не докажет,
// что мы правильно поняли transformers, но докажет, что преобразования
// обратимы и применены к тем матрицам, к которым надо.

#ifndef LLM_SERIALIZE_HF_IMPORT_H_
#define LLM_SERIALIZE_HF_IMPORT_H_

#include <string>
#include <vector>

#include "nn/deepseek_vl.h"
#include "nn/gemma3n_audio.h"
#include "nn/gemma4_audio.h"
#include "nn/gemma4_vision.h"
#include "nn/mobilenet_v5.h"
#include "nn/model.h"
#include "nn/siglip.h"
#include "serialize/hf_config.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {

// Перестановка каналов внутри каждой головы: половинки transformers <->
// наши соседние пары. Открыты ради тестов — это то самое место, где ошибка
// даёт работающую модель с неправильными ответами, и проверять его надо
// отдельно от всего остального.
//
// Вход — матрица (heads * head_stride, in_features) в раскладке transformers,
// то есть до транспонирования: переставляются строки, они же выходные каналы.
//
// head_stride — сколько строк на одну голову, rotary_dim — сколько первых из
// них поворачивает RoPE. Прочие строки головы копируются как есть, и это одно
// правило закрывает и частичный поворот, и вентиль во второй половине двойной
// проекции запросов: вентиль не поворачивается, и порядок его каналов у нас и
// у них совпадает. Полный поворот без вентиля — это head_stride, равный
// rotary_dim.
Tensor halves_to_pairs(const Tensor& input, int64_t heads, int64_t head_stride,
                       int64_t rotary_dim);
Tensor pairs_to_halves(const Tensor& input, int64_t heads, int64_t head_stride,
                       int64_t rotary_dim);

struct HfImportReport {
  int64_t tensors_used = 0;
  int64_t values_copied = 0;
  // Тензоры файла, до которых мы не дотянулись. Пустой список — хороший
  // признак: значит, в файле не осталось ничего, о чём мы не знаем.
  std::vector<std::string> unused;
  // Тензоры зрительной башни (visual.*), намеренно пропущенные у файлов с
  // изображениями. Считаются отдельно, чтобы список unused оставался
  // признаком «в файле нет ничего неизвестного».
  int64_t vision_skipped = 0;
};

// T5Gemma: энкодер и декодер читаются из одного файла. encoder — модель по
// config.encoder_model, decoder — по config.model (с перекрёстным вниманием).
// Имена: model.encoder.* и model.decoder.* — слои Gemma 2 с другими именами
// двух нормировок (pre_self_attn_layernorm, post_self_attn_layernorm), у
// декодера ещё cross_attn.{q,k,v,o}_proj и две нормировки вокруг него;
// lm_head.out_proj.weight связан с model.decoder.embed_tokens.weight.
HfImportReport import_t5gemma_weights(const SafeTensors& file,
                                      const HfConfig& config,
                                      nn::Model* encoder, nn::Model* decoder);

// T5Gemma 2: энкодер (model.encoder.text_model.*), декодер (model.decoder.*) и,
// если задана башня, SigLIP с проектором (model.encoder.vision_tower.*,
// model.encoder.multi_modal_projector.*). Слои — Gemma 3 с именами
// pre_self_attn_layernorm / post_self_attn_layernorm вместо input_layernorm /
// post_attention_layernorm; внимание декодера слитое, поэтому у него те же
// q/k/v/o_proj и q_norm/k_norm, что у обычного слоя, а перекрёстных тензоров
// нет. Таблица эмбеддингов и eoi_embedding общие у энкодера и декодера
// (_tied_weights_keys): в файле может остаться одна копия, любая из двух.
HfImportReport import_t5gemma2_weights(const SafeTensors& file,
                                       const HfConfig& config,
                                       nn::Model* encoder, nn::Model* decoder,
                                       nn::SiglipEncoder* tower = nullptr);

// Загружает веса в готовую модель. Форма модели обязана совпадать с описанием
// из config.json — за этим следит вызывающий, создавая модель по нему же.
HfImportReport import_hf_weights(const SafeTensors& file,
                                 const HfConfig& config, nn::Model* model);

// Веса зрительной башни Qwen2-VL из файла HF: тензоры лежат под приставкой
// «visual.» (прежняя выкладка) либо «model.visual.» (нынешняя). Матрицы
// линейных слоёв транспонируются в нашу раскладку (вход, выход), у Conv3d
// патчей (E, C, T, P, P) ядро сводится в (E, C * T * P * P) и тоже
// транспонируется. Отказ, если тензора нет или его форма не та. Возвращает
// число прочитанных тензоров.
int64_t import_vision_weights(const SafeTensors& file,
                              nn::VisionEncoder* tower);

// Веса башни SigLIP и проектора Gemma 3 из файла HF. Башня лежит под
// vision_tower.vision_model. (прежняя выкладка) либо vision_tower. /
// model.vision_tower. (нынешняя), проектор — под multi_modal_projector. или
// model.multi_modal_projector.; ядро Conv2d (E, C, P, P) сводится в (E, C*P*P)
// и транспонируется, а mm_input_projection_weight уже лежит как (башня, текст)
// и НЕ транспонируется. Головы пулинга (head.*) не читаются: Gemma 3 берёт
// last_hidden_state. Возвращает число прочитанных тензоров.
int64_t import_siglip_weights(const SafeTensors& file,
                              nn::SiglipEncoder* tower);

// Веса звуковой башни Gemma 3n: model.audio_tower.* (свёртки, конформер) и
// проектор model.embed_audio.* (таблица жёстких токенов, две нормировки,
// проекция). Матрицы линейных слоёв транспонируются, ядро Conv2d сводится в
// раскладку im2col, ядро depthwise Conv1d (E, 1, K) — в (E, K); веса
// нормировок и per_dim_scale читаются как есть. Отказ, если тензора нет или
// его форма не та. Возвращает число прочитанных тензоров.
int64_t import_gemma3n_audio_weights(const SafeTensors& file,
                                     nn::Gemma3nAudioEncoder* encoder);

// Веса зрительной башни Gemma 3n: timm-модель под vision_tower.timm_model.
// (с приставкой model. у нынешней обёртки) и проектор embed_vision.
// Ядра плотных Conv2d сводятся в раскладку im2col, depthwise (C, 1, kh, kw) — в
// (kh * kw, C); имена как в timm. Отказ, если тензора нет или форма не та.
// Возвращает число прочитанных тензоров.
int64_t import_gemma3n_vision_weights(const SafeTensors& file,
                                      nn::MobileNetV5Encoder* encoder);

// Веса зрительной башни Gemma 4: башня под model.vision_tower. и проектор
// model.embed_vision. (источник имён — modeling_gemma4.py). Матрицы линейных
// слоёв (в том числе Gemma4ClippableLinear: <имя>.linear.weight)
// транспонируются, таблица позиций (2, строк, hidden) сводится в (2 * строк,
// hidden), границы ограничения (скаляры) и std_bias/std_scale читаются как
// есть. Отказ, если тензора нет или форма не та. Возвращает число прочитанных
// тензоров.
int64_t import_gemma4_vision_weights(const SafeTensors& file,
                                     nn::Gemma4VisionEncoder* encoder);

// Веса звуковой башни Gemma 4: башня под model.audio_tower. и проектор
// model.embed_audio. (источник имён — modeling_gemma4.py). Ядро свёртки
// сводится в раскладку im2col, depthwise Conv1d (E, 1, K) — в (E, K), матрицы
// линейных слоёв (в том числе <имя>.linear.weight у ограничиваемых) и
// output_proj.weight транспонируются, границы ограничения и веса нормировок
// читаются как есть. Отказ, если тензора нет или форма не та. Возвращает число
// прочитанных тензоров.
int64_t import_gemma4_audio_weights(const SafeTensors& file,
                                    nn::Gemma4AudioEncoder* encoder);

// Веса зрительной части DeepSeek-VL: башня SigLIP под model.vision_model.
// (либо model.vision_model.vision_model. у прежней выкладки), выравниватель
// model.aligner., у гибридной ещё SAM (model.high_res_vision_model.), нашейник
// model.high_res_vision_neck., проектор model.high_res_vision_proj. и
// model.high_res_vision_alpha; приставки model. может не быть. Ядра свёрток
// переводятся в раскладку im2col, а относительные позиции и абсолютная позиция
// SAM читаются как есть. Возвращает число прочитанных тензоров.
int64_t import_deepseek_vl_weights(const SafeTensors& file,
                                   nn::DeepseekVlEncoder* encoder);

// Обратное преобразование: наша модель — в набор тензоров в раскладке
// HuggingFace. Нужно ровно затем, чтобы проверить прямое.
struct NamedTensor {
  std::string name;
  Tensor value;
  // Целочисленный тензор (I32) вместо value: заполняется integer_shape и
  // integers. Нужен проверкам квантованных форматов, где веса лежат
  // упакованными целыми.
  std::vector<int64_t> integer_shape;
  std::vector<int32_t> integers;
};

std::vector<NamedTensor> export_hf_weights(nn::Model* model);

// Описание модели в виде config.json — тоже для круговой проверки.
std::string hf_config_json(const nn::ModelConfig& config);

// Записывает тензоры в файл safetensors. Отдельно от экспорта, чтобы запись
// формата проверялась независимо от раскладки весов.
void write_safetensors(const std::string& path,
                       const std::vector<NamedTensor>& tensors);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_HF_IMPORT_H_
