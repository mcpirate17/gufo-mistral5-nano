// Vision check: the encoder's language-model rows for PPM images against
// llama.cpp's CPU rows (tools/vision/llama_mm_ref.cpp). Needs a GPU.
//   mistral5_nano_vision_check MMPROJ.gguf REF_DIR IMAGE.ppm [IMAGE.ppm ...]
// NANO_VISION_DUMP=DIR also writes the rows to DIR/<name>.bin.
// REF_DIR holds <name>.txt and <name>.embd.bin per image. Exit 1 when a grid
// differs, or the rows' cosines with the reference have a median below 0.995
// or a mean below 0.98. Single rows may differ much more: the tower turns
// rounding differences in a few percent of the rows into large ones, and
// llama.cpp differs from itself as much with flash attention off (docs/PLAN.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vision.hpp"
#include "vision_image.hpp"

namespace v = gufo::models::mistral5_nano::vision;

static bool ReadPpm(const std::string& path, int* w, int* h,
                    std::vector<std::uint8_t>* rgb) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  int maxval = 0;
  if (!(in >> magic >> *w >> *h >> maxval) || magic != "P6" || maxval != 255)
    return false;
  in.get();
  rgb->resize(static_cast<std::size_t>(*w) * *h * 3);
  in.read(reinterpret_cast<char*>(rgb->data()),
          static_cast<std::streamsize>(rgb->size()));
  return static_cast<std::size_t>(in.gcount()) == rgb->size();
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MMPROJ.gguf REF_DIR IMAGE.ppm...\n", argv[0]);
    return 2;
  }
  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  auto encoder = v::Encoder::Load(argv[1], &error);
  if (!encoder) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("loaded: %.2f GiB of weights in %.1f s, max %d tokens per image\n",
              static_cast<double>(encoder->weight_bytes()) / (1 << 30),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              encoder->rules().max_tokens);
  bool ok = true;
  for (int a = 3; a < argc; ++a) {
    int w = 0, h = 0;
    std::vector<std::uint8_t> rgb;
    if (!ReadPpm(argv[a], &w, &h, &rgb)) {
      std::fprintf(stderr, "cannot read %s\n", argv[a]);
      return 1;
    }
    std::string name = argv[a];
    name = name.substr(name.find_last_of('/') + 1);
    name = name.substr(0, name.find_last_of('.'));
    const v::ImagePlan plan = v::PlanImage(encoder->rules(), w, h);
    const auto pixels = v::PrepareImage(encoder->rules(), plan, rgb, w, h);
    std::vector<float> got;
    double seconds = 0;
    for (int rep = 0; rep < 2; ++rep) {  // the second run has its GEMM plans
      const auto begin = std::chrono::steady_clock::now();
      const auto rows = encoder->Encode(plan, pixels);
      seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      encoder->CopyOut(*rows, &got);
    }
    if (const char* dump = std::getenv("NANO_VISION_DUMP")) {
      std::ofstream out(std::string(dump) + "/" + name + ".bin", std::ios::binary);
      out.write(reinterpret_cast<const char*>(got.data()),
                static_cast<std::streamsize>(got.size() * sizeof(float)));
    }
    const std::size_t width = encoder->width();
    const std::size_t n_rows = got.size() / width;
    std::size_t ref_rows = 0;
    {
      std::ifstream info(std::string(argv[2]) + "/" + name + ".txt");
      std::string line;
      while (std::getline(info, line)) {
        std::istringstream s(line);
        std::string key;
        s >> key;
        if (key == "image_rows")
          s >> ref_rows;
      }
    }
    std::printf("%-14s %4dx%-4d -> %4dx%-4d, %3dx%-3d tokens, rows %zu (llama.cpp %zu), "
                "encode %.2f s, scratch %.2f GiB",
                name.c_str(), w, h, plan.width, plan.height, plan.tokens_x,
                plan.tokens_y, n_rows, ref_rows, seconds,
                static_cast<double>(encoder->ScratchBytes(plan)) / (1 << 30));
    if (n_rows != ref_rows || n_rows + 1 != plan.rows()) {
      std::printf("  GRID DIFFERS\n");
      ok = false;
      continue;
    }
    std::vector<float> ref(got.size());
    std::ifstream in(std::string(argv[2]) + "/" + name + ".embd.bin", std::ios::binary);
    in.read(reinterpret_cast<char*>(ref.data()),
            static_cast<std::streamsize>(ref.size() * sizeof(float)));
    if (static_cast<std::size_t>(in.gcount()) != ref.size() * sizeof(float)) {
      std::printf("  REFERENCE TRUNCATED\n");
      ok = false;
      continue;
    }
    double max_abs = 0, diff2 = 0, ref2 = 0, min_cos = 1, sum_cos = 0;
    std::vector<double> cosines;
    for (std::size_t r = 0; r < n_rows; ++r) {
      double dot = 0, a2 = 0, b2 = 0;
      for (std::size_t e = 0; e < width; ++e) {
        const double x = got[r * width + e], y = ref[r * width + e];
        max_abs = std::max(max_abs, std::fabs(x - y));
        diff2 += (x - y) * (x - y);
        dot += x * y;
        a2 += x * x;
        b2 += y * y;
      }
      ref2 += b2;
      const double cosine = dot / std::sqrt(a2 * b2 + 1e-30);
      min_cos = std::min(min_cos, cosine);
      sum_cos += cosine;
      cosines.push_back(cosine);
    }
    std::sort(cosines.begin(), cosines.end());
    const double median = cosines[cosines.size() / 2];
    const double mean = sum_cos / static_cast<double>(n_rows);
    const auto low = static_cast<std::size_t>(
        std::lower_bound(cosines.begin(), cosines.end(), 0.97) - cosines.begin());
    std::printf("\n               relative error %.3e, max abs diff %.3e, row cosine "
                "median %.6f mean %.6f min %.4f, below 0.97: %zu of %zu\n",
                std::sqrt(diff2 / ref2), max_abs, median, mean, min_cos, low, n_rows);
    if (median < 0.995 || mean < 0.98) {
      std::printf("               TOO FAR\n");
      ok = false;
    }
  }
  std::printf(ok ? "ok\n" : "FAILED\n");
  return ok ? 0 : 1;
}
