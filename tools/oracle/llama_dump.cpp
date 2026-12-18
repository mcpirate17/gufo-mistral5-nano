// Dumps reference activations from llama.cpp for a fixed prompt: token ids, every tensor the
// graph names through its callback (per-layer stream state, norms, indexer scores) and the
// logits of every position. Raw little-endian files plus a manifest, one directory per run.
//
// usage: llama_dump MODEL.gguf OUT_DIR PROMPT_FILE [n_gpu_layers=0] [name-prefix ...]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace {

struct Dump {
  std::string dir;
  std::vector<std::string> prefixes;
  std::map<std::string, int> seen;
  std::ofstream manifest;
};

bool Wanted(const Dump& d, const char* name) {
  if (d.prefixes.empty()) return true;
  for (const auto& p : d.prefixes) {
    if (std::strncmp(name, p.c_str(), p.size()) == 0) return true;
  }
  return false;
}

bool Callback(ggml_tensor* t, bool ask, void* user) {
  auto& d = *static_cast<Dump*>(user);
  if (ask) return t->name[0] != '\0' && Wanted(d, t->name);
  const size_t bytes = ggml_nbytes(t);
  std::vector<char> data(bytes);
  ggml_backend_tensor_get(t, data.data(), 0, bytes);
  const int index = d.seen[t->name]++;
  std::string file = std::string(t->name) + "." + std::to_string(index) + ".bin";
  for (auto& c : file) {
    if (c == '/' || c == ' ') c = '_';
  }
  std::ofstream(d.dir + "/" + file, std::ios::binary).write(data.data(), bytes);
  d.manifest << file << " " << ggml_type_name(t->type) << " " << t->ne[0] << " " << t->ne[1]
             << " " << t->ne[2] << " " << t->ne[3] << "\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL OUT_DIR PROMPT_FILE [ngl] [prefix ...]\n", argv[0]);
    return 2;
  }
  Dump dump;
  dump.dir = argv[2];
  for (int i = 5; i < argc; ++i) dump.prefixes.emplace_back(argv[i]);
  dump.manifest.open(dump.dir + "/manifest.txt");
  std::stringstream text;
  text << std::ifstream(argv[3]).rdbuf();
  const std::string prompt = text.str();

  llama_backend_init();
  auto mparams = llama_model_default_params();
  mparams.n_gpu_layers = argc > 4 ? std::atoi(argv[4]) : 0;
  llama_model* model = llama_model_load_from_file(argv[1], mparams);
  if (model == nullptr) return 1;
  const llama_vocab* vocab = llama_model_get_vocab(model);

  std::vector<llama_token> tokens(prompt.size() + 16);
  const int n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
  if (n <= 0) return 1;
  tokens.resize(n);
  {
    std::ofstream out(dump.dir + "/tokens.txt");
    for (auto t : tokens) out << t << "\n";
  }

  auto cparams = llama_context_default_params();
  cparams.n_ctx = static_cast<uint32_t>(n + 16);
  cparams.n_batch = static_cast<uint32_t>(n);
  cparams.n_ubatch = static_cast<uint32_t>(n);
  cparams.cb_eval = Callback;
  cparams.cb_eval_user_data = &dump;
  llama_context* ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr) return 1;

  llama_batch batch = llama_batch_init(n, 0, 1);
  for (int i = 0; i < n; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }
  batch.n_tokens = n;
  if (llama_decode(ctx, batch) != 0) return 1;

  const int n_vocab = llama_vocab_n_tokens(vocab);
  std::ofstream logits(dump.dir + "/logits.bin", std::ios::binary);
  for (int i = 0; i < n; ++i) {
    logits.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, i)),
                 static_cast<std::streamsize>(sizeof(float)) * n_vocab);
  }
  dump.manifest << "logits.bin f32 " << n_vocab << " " << n << " 1 1\n";
  std::fprintf(stderr, "dumped %d tokens, %zu named tensors\n", n, dump.seen.size());
  return 0;
}
