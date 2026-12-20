# Mistral 5 Nano (NemoChonk Nano 95B-A7B) model extension.

# Host side: artifact probe and registration.
gufo_extension_target(
  NAME gufo_mistral5_nano
  SOURCES
    src/chat_output.cpp
    src/chat_template.cpp
    src/extension.cpp
    src/model.cpp
    src/probe.cpp
    src/tokenizer.cpp
    src/unicode_classes.cpp
    src/vision_image.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_mistral5_nano)
  target_include_directories(gufo_mistral5_nano PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>")
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/src/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

# Device side: the reference engine (weights, kernels, forward pass).
gufo_extension_target(
  NAME gufo_mistral5_nano_hip
  SOURCES
  LINK_LIBRARIES
    gufo_mistral5_nano
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    gufo::qwen_family
    roc::hipblas
    roc::hipblaslt
)
if(TARGET gufo_mistral5_nano_hip)
  gufo_extension_hip_sources(gufo_mistral5_nano_hip
    SOURCES
      src/engine.hip.cpp
      src/gemv_bench.hip.cpp
      src/lt_gemm.hip.cpp
      src/vision.hip.cpp
    OPTIONS -O3
  )
endif()

# Provider registration and the prompt and bench drivers.
gufo_extension_target(
  NAME gufo_mistral5_nano_text
  SOURCES
    src/drivers.cpp
    src/provider.cpp
    src/runner.cpp
    src/select.cpp
  LINK_LIBRARIES
    gufo_mistral5_nano_hip
    gufo_mistral5_nano
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/mistral5_nano)

# Loader check: a synthetic GGUF and its broken variants, plus the real model
# when MISTRAL5_NANO_MODEL (or the first argument) names one. CPU only.
gufo_extension_target(
  NAME mistral5_nano_load_check
  SOURCES tests/load_check.cpp
  LINK_LIBRARIES gufo_mistral5_nano gufo_ext_runtime gufo_ext_core
)
if(TARGET mistral5_nano_load_check)
  add_test(NAME mistral5_nano.load_check COMMAND mistral5_nano_load_check)
  set_tests_properties(mistral5_nano.load_check PROPERTIES
    LABELS "mistral5_nano;cpu;gguf")
endif()

# Tokenizer check: fixed pre-tokenizer and miniature-vocabulary cases, plus a
# comparison with llama.cpp reference tokenizations when given a model and a
# reference file (see tools/tokenizer). CPU only.
gufo_extension_target(
  NAME mistral5_nano_tokenizer_check
  SOURCES tests/tokenizer_check.cpp
  LINK_LIBRARIES gufo_mistral5_nano gufo_ext_runtime gufo_ext_core
)
if(TARGET mistral5_nano_tokenizer_check)
  add_test(NAME mistral5_nano.tokenizer_check
    COMMAND mistral5_nano_tokenizer_check)
  set_tests_properties(mistral5_nano.tokenizer_check PROPERTIES
    LABELS "mistral5_nano;cpu;tokenizer")
endif()

# Chat check: JSON spelling, output parser and tool dialect cases with a fuzz,
# plus a comparison with llama.cpp's rendering of the model's chat template
# when given a model, conversations and a reference (see tools/chat). CPU only.
gufo_extension_target(
  NAME mistral5_nano_chat_check
  SOURCES tests/chat_check.cpp
  LINK_LIBRARIES gufo_mistral5_nano gufo_ext_runtime gufo_ext_core
)
if(TARGET mistral5_nano_chat_check)
  add_test(NAME mistral5_nano.chat_check COMMAND mistral5_nano_chat_check)
  set_tests_properties(mistral5_nano.chat_check PROPERTIES
    LABELS "mistral5_nano;cpu;chat")
endif()

# Forward check: the engine against tools/reference/nano_ref.py outputs (and a
# llama.cpp dump). Needs a GPU, a model and a reference directory.
gufo_extension_target(
  NAME mistral5_nano_forward_check
  SOURCES tests/forward_check.cpp
  LINK_LIBRARIES gufo_mistral5_nano_hip gufo_mistral5_nano gufo_ext_runtime
    gufo_ext_core gufo_ext_hip
)

# Vision check: the encoder's rows for PPM images against llama.cpp's CPU rows
# (tools/vision). Needs a GPU, the mmproj and a reference directory.
gufo_extension_target(
  NAME mistral5_nano_vision_check
  SOURCES tests/vision_check.cpp
  LINK_LIBRARIES gufo_mistral5_nano_hip gufo_mistral5_nano gufo_ext_runtime
    gufo_ext_core gufo_ext_hip
)
