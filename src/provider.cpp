#include <gufo/ext/generated/mistral5_nano_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "chat_output.hpp"
#include "drivers.hpp"
#include "probe.hpp"
#include "runner.hpp"

void mistral5_nano_provider_register(gufo::ext::Registry& registry) {
  namespace nano = gufo::models::mistral5_nano;
  // The runner streams the [TOOL_CALLS] token as kStreamedToolCalls, a marker
  // the host accepts (chat_output.hpp).
  gufo::ext::RegisterToolDialect(
      nano::text::MakeToolDialect(nano::kStreamedToolCalls));
  registry.AddProvider(
      gufo::ext::generated::extension_mistral5_nano::kProvider_mistral5_nano);
  registry.AddTextProvider({
      .id = "mistral5-nano",
      .probe = &nano::Probe,
      .probe_gguf = &nano::ProbeGguf,
      .create = &nano::CreateRunner,
      .bench_driver = &nano::RunBenchmark,
      .prompt_driver = &nano::RunPrompt,
      .sampling_defaults = &nano::SamplingDefaults,
      .accepts_unsized_tensors = true,
  });
}
