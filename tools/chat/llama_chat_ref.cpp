// Reference chat renderings from llama.cpp's template engine and tokenizer,
// vocabulary only (no weights, no GPU).
//
//   llama_chat_ref MODEL.gguf CONVERSATIONS.json OUT.tsv [TEMPLATE.jinja]
//
// CONVERSATIONS.json is an array of objects with `messages` and optionally
// `tools` and `reasoning_effort` (see make_conversations.py). Each is rendered
// with the chat template stored in the model, exactly as llama-server does:
// request strings are marked as input, the rendered parts are tokenized one
// by one and control-token text is parsed only in parts that come from the
// template. OUT gets one line per conversation:
//   index <TAB> ids (space separated)     or     index <TAB> ERROR message
// With TEMPLATE.jinja the tool also reports whether that file is byte-equal
// to the template stored in the model.
//
// Build against a llama.cpp checkout LLAMA with a CPU-only build-cpu:
//   g++ -std=c++17 -O1 -I LLAMA/include -I LLAMA/ggml/include -I LLAMA/common \
//       -I LLAMA/vendor llama_chat_ref.cpp \
//       LLAMA/common/jinja/{lexer,parser,runtime,string,value}.cpp \
//       LLAMA/common/{unicode,json}.cpp -L LLAMA/build-cpu/bin -lllama \
//       -lggml-base -Wl,-rpath,LLAMA/build-cpu/bin -o llama_chat_ref
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"

using json = common_json;
#include "llama.h"

namespace {

std::string ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string Piece(const llama_vocab* vocab, llama_token id) {
  char buf[256];
  const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
  return n > 0 ? std::string(buf, n) : std::string();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: llama_chat_ref MODEL.gguf CONVERSATIONS.json OUT.tsv "
                 "[TEMPLATE.jinja]\n");
    return 2;
  }
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;
  mp.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (model == nullptr) return 1;
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const char* tmpl = llama_model_chat_template(model, nullptr);
  if (tmpl == nullptr) {
    std::fprintf(stderr, "model has no chat template\n");
    return 1;
  }
  const std::string source = tmpl;
  if (argc > 4) {
    const std::string file = ReadFile(argv[4]);
    std::printf("template in model: %zu bytes; file: %zu bytes; %s\n",
                source.size(), file.size(),
                source == file ? "identical" : "DIFFERENT");
  }
  const std::string bos = Piece(vocab, llama_vocab_bos(vocab));
  const std::string eos = Piece(vocab, llama_vocab_eos(vocab));

  jinja::lexer lexer;
  auto lexed = lexer.tokenize(source);
  jinja::program prog = jinja::parse_from_tokens(lexed);

  const json all = json::parse(ReadFile(argv[2]));
  std::ofstream out(argv[3]);
  std::size_t index = 0, errors = 0;
  for (const auto& conv : all) {
    out << index++ << '\t';
    try {
      jinja::context ctx(lexed.source);
      json inp = json::object();
      inp["messages"] = conv.at("messages");
      if (conv.contains("tools")) inp["tools"] = conv.at("tools");
      if (conv.contains("reasoning_effort"))
        inp["reasoning_effort"] = conv.at("reasoning_effort");
      jinja::global_from_json(ctx, inp, jinja::MARK_INPUT);
      ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(bos));
      ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(eos));
      jinja::runtime runtime(ctx);
      auto parts = jinja::runtime::gather_string_parts(runtime.execute(prog));
      bool first = true;
      for (const auto& part : parts->val_str.parts) {
        std::vector<llama_token> ids(part.val.size() + 8);
        const int n = llama_tokenize(vocab, part.val.data(),
                                     static_cast<int>(part.val.size()),
                                     ids.data(), static_cast<int>(ids.size()),
                                     /*add_special=*/false,
                                     /*parse_special=*/!part.is_input());
        if (n < 0) throw std::runtime_error("tokenize failed");
        for (int i = 0; i < n; ++i) {
          out << (first ? "" : " ") << ids[i];
          first = false;
        }
      }
    } catch (const std::exception& e) {
      std::string what = e.what();
      for (char& c : what)
        if (c == '\n' || c == '\t') c = ' ';
      out << "ERROR " << what;
      ++errors;
    }
    out << '\n';
  }
  std::printf("conversations: %zu, template errors: %zu\n", index, errors);
  llama_model_free(model);
  return 0;
}
