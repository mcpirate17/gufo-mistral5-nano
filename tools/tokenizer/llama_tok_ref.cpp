// Reference tokenizations from llama.cpp, vocabulary only (no weights, no GPU).
//
//   llama_tok_ref MODEL.gguf CORPUS OUT
//
// CORPUS holds one hex-encoded string per line ("-" for the empty string).
// OUT gets, for each string and each flag set (bit 0 parse_special, bit 1
// add_special), one tab-separated line:
//   hex-text  flags  ids  hex-detokenized-with-specials  hex-detokenized-plain
// Build against a CPU-only llama.cpp:
//   g++ -std=c++17 -I LLAMA/include llama_tok_ref.cpp -L LLAMA/build-cpu/bin \
//       -lllama -o llama_tok_ref
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "llama.h"

namespace {

std::string FromHex(const std::string& hex) {
  std::string out;
  if (hex == "-") return out;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
  return out;
}

std::string ToHex(const std::string& bytes) {
  if (bytes.empty()) return "-";
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (const unsigned char c : bytes) {
    out.push_back(digits[c >> 4]);
    out.push_back(digits[c & 15]);
  }
  return out;
}

std::string Detokenize(const llama_vocab* vocab,
                       const std::vector<llama_token>& ids, bool special) {
  std::string out(ids.size() * 16 + 64, '\0');
  int n = llama_detokenize(vocab, ids.data(), static_cast<int>(ids.size()),
                           out.data(), static_cast<int>(out.size()), false,
                           special);
  if (n < 0) {
    out.resize(-n);
    n = llama_detokenize(vocab, ids.data(), static_cast<int>(ids.size()),
                         out.data(), static_cast<int>(out.size()), false,
                         special);
  }
  out.resize(n < 0 ? 0 : n);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: llama_tok_ref MODEL.gguf CORPUS OUT\n");
    return 2;
  }
  llama_backend_init();
  llama_model_params params = llama_model_default_params();
  params.vocab_only = true;
  params.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], params);
  if (model == nullptr) {
    std::fprintf(stderr, "cannot load %s\n", argv[1]);
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  std::ifstream corpus(argv[2]);
  std::ofstream out(argv[3]);
  std::string line;
  std::size_t count = 0;
  while (std::getline(corpus, line)) {
    if (line.empty()) continue;
    const std::string text = FromHex(line);
    for (const int flags : {0, 1, 3}) {
      std::vector<llama_token> ids(text.size() + 16);
      const int n = llama_tokenize(vocab, text.data(),
                                   static_cast<int>(text.size()), ids.data(),
                                   static_cast<int>(ids.size()),
                                   (flags & 2) != 0, (flags & 1) != 0);
      if (n < 0) {
        std::fprintf(stderr, "tokenize failed for %s\n", line.c_str());
        return 1;
      }
      ids.resize(n);
      out << line << '\t' << flags << '\t';
      if (ids.empty()) out << '-';
      for (std::size_t i = 0; i < ids.size(); ++i) {
        out << (i ? " " : "") << ids[i];
      }
      out << '\t' << ToHex(Detokenize(vocab, ids, true)) << '\t'
          << ToHex(Detokenize(vocab, ids, false)) << '\n';
    }
    ++count;
  }
  std::fprintf(stderr, "%zu strings\n", count);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
