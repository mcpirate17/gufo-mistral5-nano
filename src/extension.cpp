#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

// HIP builds register the provider from gufo_mistral5_nano_text
// (provider.cpp); without HIP the probes register with no execution factory.
void mistral5_nano_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  namespace nano = gufo::models::mistral5_nano;
  registry.AddTextProvider({
      .id = "mistral5-nano",
      .probe = &nano::Probe,
      .probe_gguf = &nano::ProbeGguf,
      .create = nullptr,
  });
#else
  (void)registry;
#endif
}
