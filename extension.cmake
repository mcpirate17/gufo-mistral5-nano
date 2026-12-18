# Mistral 5 Nano (NemoChonk Nano 95B-A7B) model extension.

# Host side: artifact probe and registration.
gufo_extension_target(
  NAME gufo_mistral5_nano
  SOURCES
    src/extension.cpp
    src/probe.cpp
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

# Device side: provider registration and (to come) the engine.
gufo_extension_target(
  NAME gufo_mistral5_nano_text
  SOURCES
    src/provider.cpp
  LINK_LIBRARIES
    gufo_mistral5_nano
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/mistral5_nano)
