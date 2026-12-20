// Forward-pass check for the Mistral 5 Nano reference engine (needs a GPU).
//
//   mistral5_nano_forward_check MODEL.gguf REF_DIR [LLAMA_DIR]
//
// REF_DIR holds tokens.txt plus the outputs of tools/reference/nano_ref.py run
// with a save directory: l_out-N.bin ([token][stream][embedding]) and
// logits.bin. The engine runs the same tokens three ways (one pass, small
// chunks, token by token) and reports, per layer, the largest difference
// relative to the largest reference value. LLAMA_DIR, a tools/oracle dump,
// adds the same comparison with llama.cpp, whose quantized activations make it
// the looser of the two.
#include <gufo/ext/gguf_reader.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"
#include "gemv_bench.hpp"
#include "model.hpp"

namespace {

namespace nano = gufo::models::mistral5_nano;

std::vector<float> ReadFloats(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    return {};
  const auto bytes = static_cast<std::size_t>(in.tellg());
  std::vector<float> data(bytes / sizeof(float));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(float)));
  return data;
}

struct Diff {
  double max_abs{0};
  double ref_max{0};
  [[nodiscard]] double rel() const { return ref_max > 0 ? max_abs / ref_max : 0; }
};

std::size_t Argmax(const float* row, std::size_t n) {
  return static_cast<std::size_t>(std::max_element(row, row + n) - row);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--index-bench")
    return gufo::models::mistral5_nano::IndexBench(argc > 2 ? std::atoi(argv[2]) : 59000,
                                                   argc > 3 ? std::atoi(argv[3]) : 2048);
  if (argc >= 2 && std::string(argv[1]) == "--gemv-bench")
    return gufo::models::mistral5_nano::GemvBench(argc > 2 ? std::atof(argv[2]) : 1.5,
                                                  argc > 3 ? std::atoi(argv[3]) : 3072);
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s MODEL.gguf REF_DIR [LLAMA_DIR]\n", argv[0]);
    return 2;
  }
  const std::string ref_dir = argv[2];
  const std::string llama_dir = argc > 3 ? argv[3] : "";
  std::vector<std::uint32_t> tokens;
  {
    std::ifstream in(ref_dir + "/tokens.txt");
    std::uint32_t id = 0;
    while (in >> id)
      tokens.push_back(id);
  }
  if (tokens.empty()) {
    std::fprintf(stderr, "no tokens in %s/tokens.txt\n", ref_dir.c_str());
    return 2;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(
      argv[1], &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto layout = nano::LoadLayout(*reader, &error);
  if (!layout) {
    std::fprintf(stderr, "layout failed: %s\n", error.c_str());
    return 1;
  }
  nano::EngineOptions options;
  options.verbose = true;
  options.chunk_tokens = 512;
  // NANO_TOPK=N replaces the indexer's top-k (as in tools/reference/nano_ref.py),
  // NANO_CTX=N the session's context.
  if (const char* v = std::getenv("NANO_TOPK"); v != nullptr)
    options.indexer_top_k = static_cast<std::uint32_t>(std::atoi(v));
  if (const char* v = std::getenv("NANO_CTX"); v != nullptr)
    options.max_context = static_cast<std::uint32_t>(std::atoi(v));
  const auto engine = nano::Engine::Create(*layout, options, &error);
  if (!engine) {
    std::fprintf(stderr, "engine failed: %s\n", error.c_str());
    return 1;
  }
  const std::size_t T = tokens.size();
  const std::size_t E = layout->config.embedding_length;
  const std::size_t S = layout->config.stream_count;
  const std::size_t V = layout->config.vocab_size;
  const std::size_t L = layout->config.trunk_layers;

  int failures = 0;
  double worst_ref = 0;
  double worst_llama = 0;
  std::size_t compared = 0;  // layer passes that had reference rows
  const nano::LayerObserver observer = [&](int layer, std::size_t first,
                                           std::size_t count,
                                           std::span<const float> streams) {
    // A long prompt arrives in several passes: each is compared with its rows.
    const auto ref = ReadFloats(ref_dir + "/l_out-" + std::to_string(layer) + ".bin");
    Diff a;
    if (ref.size() == T * S * E) {
      const float* rows = ref.data() + first * S * E;
      for (std::size_t i = 0; i < T * S * E; ++i)
        a.ref_max = std::max<double>(a.ref_max, std::fabs(ref[i]));
      for (std::size_t i = 0; i < count * S * E; ++i)
        a.max_abs = std::max<double>(a.max_abs, std::fabs(streams[i] - rows[i]));
      worst_ref = std::max(worst_ref, a.rel());
      ++compared;
    }
    if (first != 0 || count != T) {
      if (ref.size() == T * S * E)
        std::printf("layer %2d rows %zu..%zu  vs reference %.2e\n", layer, first,
                    first + count, a.rel());
      return;
    }
    Diff b;
    if (!llama_dir.empty()) {
      // llama.cpp lays the streams out [token][embedding][stream].
      const auto dump =
          ReadFloats(llama_dir + "/l_out-" + std::to_string(layer) + ".0.bin");
      if (dump.size() == T * S * E) {
        for (std::size_t t = 0; t < T; ++t) {
          for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t e = 0; e < E; ++e) {
              const float theirs = dump[(t * E + e) * S + s];
              const float ours = streams[(t * S + s) * E + e];
              b.max_abs = std::max<double>(b.max_abs, std::fabs(ours - theirs));
              b.ref_max = std::max<double>(b.ref_max, std::fabs(theirs));
            }
          }
        }
        worst_llama = std::max(worst_llama, b.rel());
      }
    }
    std::printf("layer %2d %s%s  vs reference %.2e", layer,
                layout->config.layers[layer].mixer == nano::MixerKind::kAttention
                    ? "A" : "G",
                layout->config.layers[layer].ffn == nano::FfnKind::kMoe
                    ? "E"
                    : layout->config.layers[layer].ffn == nano::FfnKind::kDense
                          ? "D" : "-",
                a.rel());
    if (!llama_dir.empty())
      std::printf("  vs llama.cpp %.2e", b.rel());
    std::printf("\n");
    std::fflush(stdout);
  };

  try {
    // One pass over the whole prompt, all logits.
    auto session = engine->NewSession();
    std::vector<float> full;
    engine->Forward(*session, tokens, true, &full, &observer);
    std::printf("worst layer vs reference %.2e", worst_ref);
    if (!llama_dir.empty())
      std::printf(", vs llama.cpp %.2e", worst_llama);
    std::printf("  (%zu layers, %zu layer passes compared)\n", L, compared);
    if (compared == 0) {
      std::fprintf(stderr, "FAIL: no reference layer matched this prompt\n");
      ++failures;
    }

    const auto compare_logits = [&](const std::string& path, const char* name) {
      const auto ref = ReadFloats(path);
      if (ref.size() != T * V) {
        std::printf("%s logits: not available\n", name);
        return;
      }
      double max_abs = 0;
      std::size_t agree = 0;
      for (std::size_t t = 0; t < T; ++t) {
        agree += Argmax(full.data() + t * V, V) == Argmax(ref.data() + t * V, V);
        for (std::size_t i = 0; i < V; ++i) {
          max_abs = std::max<double>(
              max_abs, std::fabs(full[t * V + i] - ref[t * V + i]));
        }
      }
      std::printf("%s logits: max abs diff %.3e, argmax agreement %zu/%zu\n", name,
                  max_abs, agree, T);
    };
    compare_logits(ref_dir + "/logits.bin", "reference");
    if (!llama_dir.empty())
      compare_logits(llama_dir + "/logits.bin", "llama.cpp");

    // The same tokens in small chunks and one at a time must reproduce the
    // last row: state hand-over between passes.
    const float* last = full.data() + (T - 1) * V;
    const auto consistency = [&](std::size_t step, const char* name) {
      engine->Reset(*session);
      std::vector<float> row;
      for (std::size_t at = 0; at < T; at += step) {
        const std::size_t n = std::min(step, T - at);
        engine->Forward(*session, std::span(tokens).subspan(at, n), false, &row);
      }
      double max_abs = 0;
      for (std::size_t i = 0; i < V; ++i)
        max_abs = std::max<double>(max_abs, std::fabs(row[i] - last[i]));
      const bool same = Argmax(row.data(), V) == Argmax(last, V);
      std::printf("%s: last-row max abs diff %.3e, argmax %s\n", name, max_abs,
                  same ? "same" : "DIFFERENT");
      if (!same || max_abs > 1e-2)
        ++failures;
    };
    consistency(7, "chunks of 7");
    consistency(1, "token by token");

    // The batched path: quantized activations, so it is compared with the
    // reference at a looser tolerance, and it must not depend on chunking.
    double worst_batched = 0;
    const nano::LayerObserver batched_observer =
        [&](int layer, std::size_t first, std::size_t count,
            std::span<const float> streams) {
          const auto ref =
              ReadFloats(ref_dir + "/l_out-" + std::to_string(layer) + ".bin");
          if (ref.size() != T * S * E)
            return;
          Diff a;
          const float* rows = ref.data() + first * S * E;
          for (std::size_t i = 0; i < T * S * E; ++i)
            a.ref_max = std::max<double>(a.ref_max, std::fabs(ref[i]));
          for (std::size_t i = 0; i < count * S * E; ++i)
            a.max_abs = std::max<double>(a.max_abs, std::fabs(streams[i] - rows[i]));
          worst_batched = std::max(worst_batched, a.rel());
          if (layer % 8 == 7 || layer + 1 == static_cast<int>(L))
            std::printf("batched layer %2d rows %zu..%zu vs reference %.2e\n", layer,
                        first, first + count, a.rel());
        };
    engine->Reset(*session);
    std::vector<float> batched;
    engine->Forward(*session, tokens, true, &batched, &batched_observer,
                    nano::Engine::Path::kBatched);
    {
      const auto ref = ReadFloats(ref_dir + "/logits.bin");
      double max_abs = 0;
      std::size_t agree = 0;
      std::size_t agree_exact = 0;
      for (std::size_t t = 0; t < T; ++t) {
        const std::size_t mine = Argmax(batched.data() + t * V, V);
        agree_exact += mine == Argmax(full.data() + t * V, V);
        if (ref.size() == T * V) {
          agree += mine == Argmax(ref.data() + t * V, V);
          for (std::size_t i = 0; i < V; ++i) {
            max_abs = std::max<double>(
                max_abs, std::fabs(batched[t * V + i] - ref[t * V + i]));
          }
        }
      }
      std::printf("batched: worst layer vs reference %.2e, logits max abs diff "
                  "%.3e, argmax agreement %zu/%zu (vs exact path %zu/%zu)\n",
                  worst_batched, max_abs, agree, T, agree_exact, T);
      // Short prompts: at most 3 rows apart; long ones: at most 5%.
      if (agree_exact + std::max<std::size_t>(3, T / 20) < T)
        ++failures;
    }
    const float* batched_last = batched.data() + (T - 1) * V;
    const auto batched_consistency = [&](std::size_t step, const char* name) {
      engine->Reset(*session);
      std::vector<float> row;
      for (std::size_t at = 0; at < T; at += step) {
        const std::size_t n = std::min(step, T - at);
        engine->Forward(*session, std::span(tokens).subspan(at, n), false, &row,
                        nullptr, nano::Engine::Path::kBatched);
      }
      double max_abs = 0;
      for (std::size_t i = 0; i < V; ++i)
        max_abs = std::max<double>(max_abs, std::fabs(row[i] - batched_last[i]));
      std::printf("batched %s: last-row max abs diff %.3e (%s)\n", name, max_abs,
                  max_abs == 0 ? "bit-identical" : "NOT bit-identical");
      if (max_abs != 0)
        ++failures;
    };
    batched_consistency(7, "chunks of 7");
    batched_consistency(40, "chunks of 40");
    batched_consistency(1, "token by token");

    // A longer sequence, so the batched path meets expert items of several
    // slot tiles and batches padded to many different lengths.
    {
      std::vector<std::uint32_t> longer(600);
      for (std::size_t i = 0; i < longer.size(); ++i)
        longer[i] = tokens[(i * 7 + i / T) % T];
      std::vector<float> first;
      for (const std::size_t step :
           {std::size_t{600}, std::size_t{200}, std::size_t{100}, std::size_t{33},
            std::size_t{17}, std::size_t{7}, std::size_t{1}}) {
        engine->Reset(*session);
        std::vector<float> row;
        for (std::size_t at = 0; at < longer.size(); at += step) {
          const std::size_t n = std::min(step, longer.size() - at);
          engine->Forward(*session, std::span(longer).subspan(at, n), false, &row,
                          nullptr, nano::Engine::Path::kBatched);
        }
        if (first.empty()) {
          first = row;
          continue;
        }
        double max_abs = 0;
        for (std::size_t i = 0; i < V; ++i)
          max_abs = std::max<double>(max_abs, std::fabs(row[i] - first[i]));
        std::printf("batched 600 tokens, chunks of %zu: last-row max abs diff %.3e (%s)\n",
                    step, max_abs, max_abs == 0 ? "bit-identical" : "NOT bit-identical");
        if (max_abs != 0)
          ++failures;
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "forward failed: %s\n", e.what());
    return 1;
  }
  if (worst_ref > 5e-3) {
    std::fprintf(stderr, "FAIL: layer difference from the reference above 5e-3\n");
    ++failures;
  }
  std::printf(failures == 0 ? "ok\n" : "FAILED\n");
  return failures == 0 ? 0 : 1;
}
