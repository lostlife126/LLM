cmake_minimum_required(VERSION 3.16)
project(llm CXX)

# C++14 без расширений компилятора: проект должен собираться любым
# соответствующим стандарту компилятором, без зависимостей за пределами
# стандартной библиотеки.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Тип сборки" FORCE)
endif()

option(LLM_SANITIZE "Собрать с ASan и UBSan" OFF)

if(MSVC)
  # MSVC не понимает -Wall -Wextra; для него свои ключи. Векторные ядра с
  # атрибутом target под MSVC отключены в исходниках, остаётся скалярный путь.
  add_compile_options(/W3 /utf-8 /EHsc)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")
  set(CMAKE_CXX_FLAGS_DEBUG "/Od /Zi /D_DEBUG")
else()
  # Предупреждения — ошибки. В проекте, где вся арифметика на индексах и
  # указателях, -Wsign-compare и -Wunused ловят реальные баги.
  add_compile_options(-Wall -Wextra -Werror)

  # -O3 обязателен. Векторные микроядра написаны интринсиками и собираются под
  # свои наборы инструкций через атрибут target, но всё вокруг них — упаковку,
  # нормировки, softmax — векторизует компилятор, и без -O3 он этого не делает.
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
  set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -fno-omit-frame-pointer")
endif()

if(LLM_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(llm_core
  src/core/check.cpp
  src/core/cpu.cpp
  src/core/random.cpp
  src/core/shape.cpp
  src/core/storage.cpp
  src/core/str_view.cpp
  src/core/thread_pool.cpp
  src/core/tensor.cpp
  src/autograd/nn.cpp
  src/autograd/node.cpp
  src/autograd/ops.cpp
  src/ops/conv1d.cpp
  src/ops/dropout.cpp
  src/ops/elementwise.cpp
  src/ops/embedding.cpp
  src/ops/gdn.cpp
  src/ops/fast_exp.cpp
  src/ops/loss.cpp
  src/ops/nn.cpp
  src/ops/rope.cpp
  src/ops/gemm.cpp
  src/ops/micro_kernel.cpp
  src/ops/matmul.cpp
  src/ops/reduce.cpp
  src/nn/config.cpp
  src/nn/dropout.cpp
  src/nn/emb_init.cpp
  src/nn/kv_cache.cpp
  src/nn/model.cpp
  src/nn/quantized_embedding.cpp
  src/tokenizer/bpe.cpp
  src/data/dataset.cpp
  src/serialize/checkpoint.cpp
  src/tokenizer/chat_template.cpp
  src/tokenizer/hf_tokenizer.cpp
  src/tokenizer/pretokenize.cpp
  src/tokenizer/unicode_nfc.cpp
  src/tokenizer/unicode_nfc_tables.cpp
  src/tokenizer/unicode_tables.cpp
  src/tokenizer/utf8.cpp
  src/serialize/hf_config.cpp
  src/serialize/hf_import.cpp
  src/serialize/json.cpp
  src/serialize/gguf.cpp
  src/serialize/gguf_import.cpp
  src/serialize/gguf_export.cpp
  src/serialize/gguf_writer.cpp
  src/serialize/safetensors.cpp
  src/train/optimizer.cpp
  src/train/schedule.cpp
  src/train/resume.cpp
  src/train/trainer.cpp
  src/infer/sampler.cpp
  src/infer/generate.cpp
  src/infer/gguf_runner.cpp
)
target_include_directories(llm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Потоки. Ищутся через find_package, а не флагом -pthread напрямую: флаг у
# разных систем разный, а зависимость обязана дойти до всех, кто ссылается на
# llm_core, — поэтому PUBLIC.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(llm_core PUBLIC Threads::Threads)

add_executable(bench_gemm apps/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE llm_core)

add_executable(bench_exp apps/bench_exp.cpp)
target_link_libraries(bench_exp PRIVATE llm_core)

if(NOT MSVC)
  # Замер написан на AVX-512 с атрибутом target, которого у MSVC нет.
  add_executable(bench_qk apps/bench_qk.cpp)
  target_link_libraries(bench_qk PRIVATE llm_core)
endif()

add_executable(lora_scope apps/lora_scope.cpp)
target_link_libraries(lora_scope PRIVATE llm_core)

add_executable(bpe_train apps/bpe_train.cpp)
target_link_libraries(bpe_train PRIVATE llm_core)

add_executable(tokenize_dump apps/tokenize_dump.cpp)
target_link_libraries(tokenize_dump PRIVATE llm_core)

add_executable(bench_model apps/bench_model.cpp)
target_link_libraries(bench_model PRIVATE llm_core)

add_executable(train apps/train.cpp)
target_link_libraries(train PRIVATE llm_core)
if(WIN32)
  # train пишет пиковый RSS через GetProcessMemoryInfo (psapi).
  target_link_libraries(train PRIVATE psapi)
endif()

add_executable(generate apps/generate.cpp)
target_link_libraries(generate PRIVATE llm_core)

add_executable(eval_checkpoint apps/eval_checkpoint.cpp)
target_link_libraries(eval_checkpoint PRIVATE llm_core)

add_executable(ablate apps/ablate.cpp)
target_link_libraries(ablate PRIVATE llm_core)

add_executable(finetune apps/finetune.cpp)
target_link_libraries(finetune PRIVATE llm_core)

add_executable(import_hf apps/import_hf.cpp)
target_link_libraries(import_hf PRIVATE llm_core)

add_executable(gguf_info apps/gguf_info.cpp)
target_link_libraries(gguf_info PRIVATE llm_core)

add_executable(param_count apps/param_count.cpp)
target_link_libraries(param_count PRIVATE llm_core)

add_executable(import_gguf apps/import_gguf.cpp)
target_link_libraries(import_gguf PRIVATE llm_core)

add_executable(gguf_generate apps/gguf_generate.cpp)
target_link_libraries(gguf_generate PRIVATE llm_core)

add_executable(export_gguf apps/export_gguf.cpp)
target_link_libraries(export_gguf PRIVATE llm_core)

enable_testing()

add_executable(llm_tests
  tests/gradcheck.cpp
  tests/testing.cpp
  tests/test_main.cpp
  tests/test_autograd.cpp
  tests/test_bpe.cpp
  tests/test_chat_template.cpp
  tests/test_check.cpp
  tests/test_dropout.cpp
  tests/test_elementwise.cpp
  tests/test_fast_exp.cpp
  tests/test_gemm.cpp
  tests/test_gguf.cpp
  tests/test_gguf_import.cpp
  tests/test_gguf_export.cpp
  tests/test_gguf_runner.cpp
  tests/test_grad.cpp
  tests/test_hf.cpp
  tests/test_hf_tokenizer.cpp
  tests/test_infer.cpp
  tests/test_json.cpp
  tests/test_lora.cpp
  tests/test_pretokenize.cpp
  tests/test_safetensors.cpp
  tests/test_matmul.cpp
  tests/test_model.cpp
  tests/test_emb_init.cpp
  tests/test_qwen4.cpp
  tests/test_nn.cpp
  tests/test_random.cpp
  tests/test_shape.cpp
  tests/test_span.cpp
  tests/test_storage.cpp
  tests/test_str_view.cpp
  tests/test_tensor.cpp
  tests/test_threads.cpp
  tests/test_train.cpp
  tests/test_ema.cpp
  tests/test_variants.cpp
  tests/test_util.cpp
)
target_link_libraries(llm_tests PRIVATE llm_core)
target_include_directories(llm_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)

# Отдельная запись ctest на каждый набор: при падении сразу видно, какой
# компонент сломан, без чтения общего лога.
set(LLM_TEST_SUITES
  Autograd
  Bpe
  ChatTemplate
  Check
  Dropout
  Elementwise
  FastExp
  Grad
  Hf
  HfTokenizer
  Infer
  Json
  Lora
  Gemm
  Gguf
  GgufExport
  GgufImport
  GgufRunner
  Matmul
  Model
  Nn
  Pretokenize
  Rng
  Safetensors
  Sampler
  Shape
  Span
  Storage
  StrView
  Tensor
  Threads
  Train
  Variants
  Util
)
foreach(suite ${LLM_TEST_SUITES})
  add_test(NAME ${suite} COMMAND llm_tests ${suite})
endforeach()
