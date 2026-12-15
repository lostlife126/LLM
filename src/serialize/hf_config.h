// Чтение config.json от HuggingFace.
//
// Файл описывает форму модели, и почти все его поля у нас есть. Опасны не они,
// а те, которых у нас нет. Незнакомое поле, пропущенное молча, даёт модель,
// которая загрузилась, запустилась и выдаёт связный мусор: скажем,
// attention_bias добавляет свободные члены к проекциям, и без них веса
// остаются правильными, а ответы — нет.
//
// Поэтому разбор устроен наоборот обычному: не «прочитать, что понимаем», а
// «убедиться, что всё остальное имеет безопасное значение». Список
// безобидных полей — тех, что не влияют на вычисление, — задан явно, и всё,
// чего нет ни в нём, ни среди читаемых, останавливает загрузку с указанием
// имени поля.

#ifndef LLM_SERIALIZE_HF_CONFIG_H_
#define LLM_SERIALIZE_HF_CONFIG_H_

#include <string>
#include <vector>

#include "nn/config.h"
#include "nn/deepseek_vl.h"
#include "nn/gemma4_audio.h"
#include "nn/gemma4_vision.h"
#include "nn/siglip.h"
#include "nn/vision.h"
#include "serialize/quant_formats.h"

namespace llm {
namespace serialize {

struct HfConfig {
  nn::ModelConfig model;

  // Что осталось в файле сверх прочитанного. Не ошибка: сюда попадают поля
  // вроде transformers_version, по которым видно, чем модель выложена.
  std::vector<std::string> ignored;

  // Связаны ли эмбеддинги с выходной проекцией. Дублирует поле в model, но
  // нужно отдельно: от него зависит, ждать ли в файле весов lm_head.
  bool tie_embeddings = true;

  // Идентификаторы служебных токенов. Для вычисления не нужны, для генерации
  // нужны: без eos нечем остановиться.
  int64_t bos_token_id = -1;
  int64_t eos_token_id = -1;

  std::string architecture;

  // Блочное квантование весов (quantization_config у DeepSeek в FP8): размер
  // блока масштаба по строкам и по столбцам матрицы «выход × вход». Нули —
  // файл не квантован. Сами веса разворачивает импорт, а здесь только то, что
  // для этого нужно знать.
  int64_t fp8_block_rows = 0;
  int64_t fp8_block_cols = 0;

  // Квантование из quantization_config. Для fp8 блочные масштабы в полях выше,
  // для GPTQ и AWQ — упаковка целых (см. serialize/quant_formats.h).
  QuantInfo quant;

  // Сколько модулей MTP объявлено в файле (num_nextn_predict_layers). Сами по
  // себе они не включаются: модуль нужен только генерации по черновикам или
  // дообучению, и коэффициент потери, без которого модель с модулем не
  // собирается, выбирает вызывающий. Включение — request_mtp.
  int64_t mtp_modules_in_file = 0;

  // Файл описывает модель с изображениями (qwen2_vl, qwen2_5_vl, qwen3_vl):
  // читается только текстовая часть, а веса её лежат под приставкой
  // model.language_model. (либо без неё, у файлов старой выкладки), рядом с
  // тензорами зрительной башни, которой у нас нет.
  bool vision_wrapper = false;

  // Зрительная башня Qwen2-VL или Qwen2.5-VL, если файл её описывает
  // (model_type qwen2_vl / qwen2_5_vl с vision_config; vision.family говорит,
  // чья). У qwen3_vl башня другая (глубинные признаки, позиции из таблицы) — её
  // не читаем, и has_vision у неё ложно.
  bool has_vision = false;
  nn::VisionConfig vision;
  // Служебные токены изображений из config.json; -1, если поля нет. Заглушки
  // image_token_id в тексте заменяются векторами башни.
  // Башня SigLIP и проектор Gemma 3 (model_type gemma3 с vision_config); у
  // остальных семейств ложно. Токены заглушки, начала и конца изображения —
  // image_token_id, vision_start_token_id (boi) и vision_end_token_id (eoi).
  bool has_siglip = false;
  nn::SiglipConfig siglip;
  // DeepSeek-VL (model_type deepseek_vl / deepseek_vl_hybrid): SigLIP, у
  // гибридной ещё SAM, и выравниватель; image_token_id — заглушка (умолчание
  // 100015).
  // ShieldGemma 2 (model_type shieldgemma2): Gemma 3 с головой «Yes/No» —
  // вероятность ответа Yes или No на последней позиции
  // (modeling_shieldgemma2.py, умолчания 10784 и 3771 — getattr в
  // конструкторе).
  bool shieldgemma2 = false;
  // T5Gemma (model_type t5gemma): энкодер-декодер. model — ДЕКОДЕР (с
  // cross_attention_width = ширине энкодера), encoder_model — энкодер
  // (двунаправленный, с окном радиуса sliding_window - 1).
  bool t5gemma = false;
  // T5Gemma 2 (model_type t5gemma2): энкодер-декодер Gemma 3 со слитым
  // вниманием. model — декодер (cross_merged), encoder_model — энкодер с
  // SigLIP (has_siglip/siglip, image_token_id — заглушка, vision_start/end —
  // boi и eoi). Признак t5gemma при этом ложен: импорт у них разный.
  bool t5gemma2 = false;
  nn::ModelConfig encoder_model;
  int64_t yes_token_index = 10784;
  int64_t no_token_index = 3771;
  bool has_deepseek_vl = false;
  nn::DeepseekVlConfig deepseek_vl;
  // Зрительная башня Gemma 4 (model_type gemma4 с vision_config); text_hidden
  // берётся у текстовой части. image_token_id — заглушка, vision_start/end —
  // boi_token_id и eoi_token_id.
  bool has_gemma4_vision = false;
  nn::Gemma4VisionConfig gemma4_vision;
  // Звуковая башня Gemma 4 (audio_config); text_hidden берётся у текстовой
  // части. audio_token_id — заглушка, boa/eoa — начало и конец звука (-1, если
  // поля нет).
  bool has_gemma4_audio = false;
  nn::Gemma4AudioConfig gemma4_audio;
  int64_t audio_token_id = -1;
  int64_t audio_start_token_id = -1;
  int64_t audio_end_token_id = -1;
  int64_t image_token_id = -1;
  int64_t video_token_id = -1;
  int64_t vision_start_token_id = -1;
  int64_t vision_end_token_id = -1;

  // Файл Qwen3-Next: вычисление то же, что у Qwen3.5, а линейные проекции
  // слоя линейного внимания лежат слитыми и перемешанными по группам ключей
  // (in_proj_qkvz, in_proj_ba), а не четырьмя матрицами. Читает их импорт.
  bool fused_linear_projections = false;
};

// Включает первые depth модулей MTP из объявленных в файле. loss_coef нужен
// только обучению (потеря модулей входит в неё с этим весом); при одном выводе
// подойдёт любое положительное число.
void request_mtp(HfConfig* config, int64_t depth, float loss_coef);

// max_seq_len берётся не из файла: max_position_embeddings у современных
// моделей доходит до сотен тысяч, а у нас маска и KV-кэш растут квадратом
// длины. Ограничение задаётся снаружи и на веса не влияет — RoPE считает
// позиции на лету, поэтому окно короче объявленного совершенно законно.
HfConfig read_hf_config(const std::string& path, int64_t max_seq_len);

// Разбор из готовой строки — для тестов и для случая, когда файл уже прочитан.
HfConfig parse_hf_config(const std::string& text, const std::string& origin,
                         int64_t max_seq_len);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_HF_CONFIG_H_
