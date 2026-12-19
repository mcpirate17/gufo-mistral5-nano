#include <gufo/ext/generated/mistral5_nano_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "drivers.hpp"
#include "probe.hpp"

void mistral5_nano_provider_register(gufo::ext::Registry& registry) {
  namespace nano = gufo::models::mistral5_nano;
  registry.AddProvider(
      gufo::ext::generated::extension_mistral5_nano::kProvider_mistral5_nano);
  registry.AddTextProvider({
      .id = "mistral5-nano",
      .probe = &nano::Probe,
      .probe_gguf = &nano::ProbeGguf,
      // The serving runner needs the cache adapter (docs/PLAN.md, M8).
      .create = nullptr,
      .bench_driver = &nano::RunBenchmark,
      .prompt_driver = &nano::RunPrompt,
      .sampling_defaults = &nano::SamplingDefaults,
      .accepts_unsized_tensors = true,
  });
}
