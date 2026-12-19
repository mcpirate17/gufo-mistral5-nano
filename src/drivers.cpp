// `gufo prompt` and `gufo bench` drivers for Mistral 5 Nano, on the reference
// engine: one session, no drafting, contexts up to the indexer's top-k.
#include "drivers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

namespace gufo::models::mistral5_nano {
namespace {

using Clock = std::chrono::steady_clock;

// Context of a session when the caller names none.
constexpr std::uint32_t kDefaultContext = 65536;

void PrintModelLoadTime(Clock::time_point start, bool success = true) {
  if (start == Clock::time_point{})
    return;
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      Clock::now() - start)
                      .count();
  std::cerr << "Model loaded in " << ms << " ms ("
            << (success ? "success" : "failed") << ").\n";
}

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

struct Loaded {
  std::optional<ModelLayout> layout;
  std::optional<text::Tokenizer> tokenizer;
  std::unique_ptr<Engine> engine;
};

bool Load(const core::GgufReader& reader, std::uint32_t max_context,
          std::uint32_t chunk_tokens, bool verbose, Loaded* out) {
  std::string error;
  out->layout = LoadLayout(reader, &error);
  if (!out->layout) {
    std::cerr << "Error loading Mistral 5 Nano: " << error << '\n';
    return false;
  }
  out->tokenizer = text::Tokenizer::Load(reader, &error);
  if (!out->tokenizer) {
    std::cerr << "Error loading the Mistral 5 Nano tokenizer: " << error << '\n';
    return false;
  }
  // The model's own context (1M tokens) would take 21 GiB of state per session.
  const std::uint32_t limit = out->layout->config.context_length;
  EngineOptions options;
  options.max_context = max_context == 0 ? std::min(limit, kDefaultContext) : max_context;
  if (options.max_context > limit) {
    std::cerr << "Note: context limited to the model's " << limit << " tokens\n";
    options.max_context = limit;
  }
  options.chunk_tokens = chunk_tokens;
  options.verbose = verbose;
  out->engine = Engine::Create(*out->layout, options, &error);
  if (!out->engine) {
    std::cerr << "Error creating the Mistral 5 Nano engine: " << error << '\n';
    return false;
  }
  return true;
}

std::optional<ReasoningEffort> ParseEffort(std::string_view text) {
  if (text == "minimal")
    return ReasoningEffort::kMinimal;
  if (text == "low")
    return ReasoningEffort::kLow;
  if (text == "medium")
    return ReasoningEffort::kMedium;
  if (text == "high")
    return ReasoningEffort::kHigh;
  if (text == "xhigh")
    return ReasoningEffort::kXHigh;
  if (text == "max")
    return ReasoningEffort::kMax;
  return std::nullopt;
}

// Bytes at the end of `text` that start a UTF-8 sequence without finishing it.
std::size_t IncompleteUtf8Tail(std::string_view text) {
  const std::size_t n = text.size();
  for (std::size_t back = 1; back <= std::min<std::size_t>(n, 4); ++back) {
    const auto byte = static_cast<unsigned char>(text[n - back]);
    if ((byte & 0xC0U) == 0x80U)
      continue;
    std::size_t need = 1;
    if ((byte & 0xE0U) == 0xC0U) {
      need = 2;
    } else if ((byte & 0xF0U) == 0xE0U) {
      need = 3;
    } else if ((byte & 0xF8U) == 0xF0U) {
      need = 4;
    }
    return need > back ? back : 0;
  }
  return 0;
}

std::vector<std::uint32_t> ToUnsigned(const std::vector<std::int32_t>& ids) {
  return {ids.begin(), ids.end()};
}

struct BenchStats {
  double mean{0};
  double stddev{0};
};

BenchStats Stats(const std::vector<double>& values) {
  BenchStats s;
  if (values.empty())
    return s;
  for (const double v : values)
    s.mean += v;
  s.mean /= static_cast<double>(values.size());
  for (const double v : values)
    s.stddev += (v - s.mean) * (v - s.mean);
  s.stddev = std::sqrt(s.stddev / static_cast<double>(values.size()));
  return s;
}

constexpr std::string_view kBenchText =
    "The quick brown fox jumps over the lazy dog while the engineers measure "
    "how many tokens each second the model can read and write. Numbers such as "
    "1234567 and 3.14159 appear between words, punctuation follows; then the "
    "paragraph repeats with small changes so that the text never settles.\n";

}  // namespace

std::optional<sampling::TextSamplingDefaults> SamplingDefaults(
    const core::GgufReader&) {
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 1.0F;
  values.min_p = 0.005F;
  return sampling::TextSamplingDefaults{values, values, values};
}

int RunPrompt(const ext::TextPromptOptions& opt, const core::GgufReader& reader,
              Clock::time_point load_start) {
  if (!opt.image_paths.empty()) {
    std::cerr << "Error: Mistral 5 Nano image input is not ported yet\n";
    PrintModelLoadTime(load_start, false);
    return 1;
  }
  if (!opt.speculative_backend.empty() && opt.speculative_backend != "off") {
    std::cerr << "Error: Mistral 5 Nano drafting is not ported yet\n";
    PrintModelLoadTime(load_start, false);
    return 1;
  }
  Loaded model;
  if (!Load(reader, opt.max_context, 2048, opt.verbose, &model)) {
    PrintModelLoadTime(load_start, false);
    return 1;
  }
  PrintModelLoadTime(load_start);
  const text::Tokenizer& tokenizer = *model.tokenizer;

  std::vector<std::int32_t> prompt;
  if (opt.use_chat_template) {
    std::string error;
    const auto chat = text::ChatTemplate::Create(tokenizer, &error);
    if (!chat) {
      std::cerr << "Error: " << error << '\n';
      return 1;
    }
    ext::ChatRequest request;
    if (!opt.system_prompt.empty())
      request.messages.emplace_back(ext::ChatRole::kSystem, opt.system_prompt);
    request.messages.emplace_back(ext::ChatRole::kUser, opt.prompt_text);
    request.reasoning.enabled = opt.thinking_mode();
    request.reasoning.effort = ParseEffort(opt.reasoning_effort);
    prompt = chat->Render(request);
  } else {
    prompt = tokenizer.Tokenize(opt.prompt_text, true, true);
  }
  if (prompt.empty()) {
    std::cerr << "Error: the prompt produced no tokens\n";
    return 1;
  }
  const std::size_t limit = model.engine->max_context();
  if (prompt.size() + opt.max_tokens > limit) {
    std::cerr << "Error: prompt (" << prompt.size() << " tokens) and output ("
              << opt.max_tokens << ") exceed the " << limit
              << "-token context of the reference engine\n";
    return 1;
  }
  if (opt.verbose) {
    std::cout << "[Engine]: Mistral 5 Nano reference engine, ROCm (HIP)\n"
              << "Prompt tokens: " << prompt.size() << '\n'
              << "Max tokens: " << opt.max_tokens << '\n'
              << "--- Generation Output ---\n";
  }

  try {
    auto session = model.engine->NewSession();
    std::vector<float> logits;
    const auto prefill_start = Clock::now();
    // NANO_PREFILL=exact reads the prompt on the float path, to measure what
    // the batched path's 8-bit activations change. NANO_TOKENS_OUT=FILE writes
    // the generated token ids, one per line.
    const char* prefill_mode = std::getenv("NANO_PREFILL");
    const bool exact_prefill =
        prefill_mode != nullptr && std::string_view(prefill_mode) == "exact";
    model.engine->Forward(*session, ToUnsigned(prompt), false, &logits, nullptr,
                          exact_prefill ? Engine::Path::kExact
                                        : Engine::Path::kBatched);
    const double prefill_seconds = Seconds(prefill_start);
    std::ofstream tokens_out;
    if (const char* path = std::getenv("NANO_TOKENS_OUT"); path != nullptr)
      tokens_out.open(path);

    const std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
    sampling::SamplerState sampler(opt.sampling, history);
    std::vector<std::int32_t> pending;
    std::string held;
    std::size_t generated = 0;
    const auto generation_start = Clock::now();
    while (generated < opt.max_tokens) {
      const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
      sampler.Accept(static_cast<sampling::TokenId>(token));
      if (token == tokenizer.eos_id())
        break;
      ++generated;
      if (tokens_out.is_open())
        tokens_out << token << '\n';
      const std::int32_t one[] = {token};
      held += tokenizer.Detokenize(one, true);
      const std::size_t keep = IncompleteUtf8Tail(held);
      std::cout << std::string_view(held).substr(0, held.size() - keep)
                << std::flush;
      held.erase(0, held.size() - keep);
      if (generated == opt.max_tokens)
        break;
      const std::uint32_t next[] = {static_cast<std::uint32_t>(token)};
      model.engine->Forward(*session, next, false, &logits);
    }
    std::cout << held << '\n';
    const double generation_seconds = Seconds(generation_start);
    std::cerr << "[Timing]: prompt " << prompt.size() << " tokens in "
              << prefill_seconds << " s ("
              << static_cast<double>(prompt.size()) / prefill_seconds
              << " tok/s), generated " << generated << " tokens in "
              << generation_seconds << " s ("
              << (generation_seconds > 0
                      ? static_cast<double>(generated) / generation_seconds
                      : 0.0)
              << " tok/s)\n";
  } catch (const std::exception& e) {
    std::cerr << "\nError: Mistral 5 Nano generation failed: " << e.what() << '\n';
    return 1;
  }
  return 0;
}

int RunBenchmark(const ext::TextBenchOptions& options,
                 const std::shared_ptr<const core::GgufReader>& reader,
                 Clock::time_point load_start) {
  if (!options.speculative_backend.empty() &&
      options.speculative_backend != "off") {
    std::cerr << "Error: Mistral 5 Nano drafting is not ported yet\n";
    PrintModelLoadTime(load_start, false);
    return 1;
  }
  for (const std::size_t c : options.concurrency) {
    if (c != 1) {
      std::cerr << "Error: the Mistral 5 Nano reference engine benches one "
                   "session at a time\n";
      PrintModelLoadTime(load_start, false);
      return 1;
    }
  }
  Loaded model;
  if (!Load(*reader, options.max_context, 2048, options.verbose, &model)) {
    PrintModelLoadTime(load_start, false);
    return 1;
  }
  PrintModelLoadTime(load_start);
  const std::size_t limit = model.engine->max_context();

  // A long, non-repeating token stream to read prompts from.
  std::string corpus;
  for (int i = 0; corpus.size() < limit * 8; ++i)
    corpus += std::to_string(i) + ". " + std::string(kBenchText);
  const auto tokens =
      ToUnsigned(model.tokenizer->Tokenize(corpus, true, false));
  if (tokens.size() < limit) {
    std::cerr << "Error: benchmark text is too short\n";
    return 1;
  }

  const double size_gib =
      static_cast<double>(reader->GetSize()) / (1024.0 * 1024.0 * 1024.0);
  const std::string model_name(
      reader->GetMetadataString("general.name").value_or("Mistral 5 Nano"));
  std::ostringstream size_text;
  size_text << std::fixed << std::setprecision(2) << size_gib << " GiB";
  std::cout << "| " << std::left << std::setw(32) << "model"
            << " | " << std::right << std::setw(10) << "size"
            << " | " << std::left << std::setw(10) << "backend"
            << " | " << std::right << std::setw(18) << "test"
            << " | " << std::right << std::setw(21) << "t/s"
            << " |\n"
            << "| " << std::string(32, '-') << " | " << std::string(10, '-')
            << " | " << std::string(10, '-') << " | " << std::string(18, '-')
            << " | " << std::string(21, '-') << " |\n";
  const auto print = [&](const std::string& test, const BenchStats& stats) {
    std::ostringstream throughput;
    throughput << std::fixed << std::setprecision(2) << stats.mean << " ± "
               << stats.stddev;
    std::cout << "| " << std::left << std::setw(32) << model_name << " | "
              << std::right << std::setw(10) << size_text.str() << " | "
              << std::left << std::setw(10) << "ROCm (HIP)"
              << " | " << std::right << std::setw(18) << test << " | "
              << std::right << std::setw(21) << throughput.str() << " |\n"
              << std::flush;
  };
  const auto name = [](std::string_view kind, std::size_t n, std::size_t depth) {
    std::string out = std::string(kind) + std::to_string(n);
    if (depth > 0)
      out += " @ d" + std::to_string(depth);
    return out;
  };

  try {
    auto session = model.engine->NewSession();
    std::vector<float> logits;
    const std::size_t repetitions = std::max<std::size_t>(options.repetitions, 1);
    for (const std::size_t depth : options.n_depths) {
      for (const std::size_t n_prompt : options.n_prompts) {
        if (n_prompt == 0)
          continue;
        if (depth + n_prompt > limit) {
          std::cerr << "Error: pp" << n_prompt << " at depth " << depth
                    << " exceeds the " << limit
                    << "-token context of the reference engine\n";
          return 1;
        }
        std::vector<double> runs;
        for (std::size_t r = 0; r < repetitions; ++r) {
          model.engine->Reset(*session);
          if (depth > 0) {
            model.engine->Forward(*session, std::span(tokens).first(depth), false,
                                  &logits, nullptr, Engine::Path::kBatched);
          }
          const auto start = Clock::now();
          model.engine->Forward(*session,
                                std::span(tokens).subspan(depth, n_prompt), false,
                                &logits, nullptr, Engine::Path::kBatched);
          runs.push_back(static_cast<double>(n_prompt) / Seconds(start));
        }
        print(name("pp", n_prompt, depth), Stats(runs));
      }
      for (const std::size_t n_gen : options.n_gens) {
        if (n_gen == 0)
          continue;
        const std::size_t prefix = depth > 0 ? depth : 16;
        if (prefix + n_gen > limit) {
          std::cerr << "Error: tg" << n_gen << " at depth " << depth
                    << " exceeds the " << limit
                    << "-token context of the reference engine\n";
          return 1;
        }
        std::vector<double> runs;
        for (std::size_t r = 0; r < repetitions; ++r) {
          model.engine->Reset(*session);
          model.engine->Forward(*session, std::span(tokens).first(prefix), false,
                                &logits, nullptr, Engine::Path::kBatched);
          const std::vector<sampling::TokenId> history(
              tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(prefix));
          sampling::SamplerState sampler(options.sampling, history);
          const auto start = Clock::now();
          for (std::size_t i = 0; i < n_gen; ++i) {
            const auto token = sampler.Sample(logits);
            sampler.Accept(token);
            const std::uint32_t next[] = {static_cast<std::uint32_t>(token)};
            model.engine->Forward(*session, next, false, &logits);
          }
          runs.push_back(static_cast<double>(n_gen) / Seconds(start));
        }
        print(name("tg", n_gen, depth), Stats(runs));
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: Mistral 5 Nano benchmark failed: " << e.what() << '\n';
    return 1;
  }
  return 0;
}

}  // namespace gufo::models::mistral5_nano
