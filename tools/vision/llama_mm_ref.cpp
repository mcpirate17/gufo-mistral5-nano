// Reference image embeddings from llama.cpp's mtmd, CPU only.
//   llama_mm_ref MODEL.gguf MMPROJ.gguf OUT_DIR IMAGE.ppm [IMAGE.ppm ...]
// MODEL is loaded vocabulary-only (mtmd needs its tokens and embedding width).
// Each IMAGE is a binary PPM (P6, maxval 255), so no image decoder is involved.
// Writes OUT_DIR/<name>.embd.bin (float32 rows of the image chunk) and
// OUT_DIR/<name>.txt: rows, embedding width, and the token ids of the text
// chunks mtmd puts around the image.
#include <cstdio>
#include "ggml.h"
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"

static bool ReadPpm(const std::string& path, int* w, int* h, std::vector<unsigned char>* rgb) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  int maxval = 0;
  if (!(in >> magic >> *w >> *h >> maxval) || magic != "P6" || maxval != 255) return false;
  in.get();
  rgb->resize(static_cast<size_t>(*w) * *h * 3);
  in.read(reinterpret_cast<char*>(rgb->data()), static_cast<std::streamsize>(rgb->size()));
  return static_cast<size_t>(in.gcount()) == rgb->size();
}

static bool TraceNode(ggml_tensor* t, bool ask, void*) {
  const std::string name = t->name;
  const bool wanted = name == "inp_raw" || name == "pre_ln" ||
                      name.rfind("layer_out-", 0) == 0 || name == "attn_out-0" ||
                      name == "Qcur-0" || name == "Qcur_pos-0" || name == "ffn_out-0";
  if (ask)
    return wanted;
  if (wanted && t->type == GGML_TYPE_F32) {
    std::FILE* out = std::fopen(
        (std::string(std::getenv("MM_TRACE")) + "/" + name + ".bin").c_str(), "wb");
    std::fwrite(t->data, 1, ggml_nbytes(t), out);
    std::fclose(out);
    std::fprintf(stderr, "trace %s [%lld %lld %lld %lld]\n", t->name,
                 (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                 (long long)t->ne[3]);
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s MODEL.gguf MMPROJ.gguf OUT_DIR IMAGE.ppm...\n", argv[0]);
    return 2;
  }
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;
  mp.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (model == nullptr) return 1;
  mtmd_context_params cp = mtmd_context_params_default();
  cp.use_gpu = false;
  cp.warmup = false;
  cp.n_threads = 16;
  // MM_NO_FLASH=1 takes the plain attention path (keys and values stay float
  // instead of half): a second reference that shows how far the tower's
  // output moves under rounding alone.
  if (std::getenv("MM_NO_FLASH") != nullptr)
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  // MM_TRACE=DIR writes these graph nodes of each encode to DIR/<node>.bin.
  if (std::getenv("MM_TRACE") != nullptr)
    cp.cb_eval = TraceNode;
  mtmd_context* ctx = mtmd_init_from_file(argv[2], model, cp);
  if (ctx == nullptr) return 1;
  // A vocabulary-only load reports no embedding width; MM_WIDTH supplies it
  // (3072 for Mistral 5 Nano).
  int width = llama_model_n_embd_inp(model);
  if (const char* w = std::getenv("MM_WIDTH"))
    width = std::atoi(w);
  if (width <= 0) {
    std::fprintf(stderr, "embedding width unknown: set MM_WIDTH\n");
    return 1;
  }
  for (int a = 4; a < argc; ++a) {
    int w = 0, h = 0;
    std::vector<unsigned char> rgb;
    if (!ReadPpm(argv[a], &w, &h, &rgb)) {
      std::fprintf(stderr, "cannot read %s\n", argv[a]);
      return 1;
    }
    mtmd_bitmap* bitmap = mtmd_bitmap_init(w, h, rgb.data());
    const std::string prompt = std::string("A") + mtmd_default_marker() + "B";
    mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bitmaps[] = {bitmap};
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) return 1;
    std::string name = argv[a];
    name = name.substr(name.find_last_of('/') + 1);
    name = name.substr(0, name.find_last_of('.'));
    const std::string base = std::string(argv[3]) + "/" + name;
    std::FILE* info = std::fopen((base + ".txt").c_str(), "w");
    std::fprintf(info, "image %d %d\n", w, h);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
      const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
      if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n = 0;
        const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n);
        std::fprintf(info, "text");
        for (size_t k = 0; k < n; ++k) std::fprintf(info, " %d", t[k]);
        std::fprintf(info, "\n");
      } else {
        const size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
        if (mtmd_encode_chunk(ctx, chunk) != 0) return 1;
        const float* e = mtmd_get_output_embd(ctx);
        std::fprintf(info, "image_rows %zu %d\n", rows, width);
        std::FILE* out = std::fopen((base + ".embd.bin").c_str(), "wb");
        std::fwrite(e, sizeof(float), rows * width, out);
        std::fclose(out);
      }
    }
    std::fclose(info);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    std::fprintf(stderr, "%s done\n", name.c_str());
  }
  mtmd_free(ctx);
  llama_model_free(model);
  return 0;
}
