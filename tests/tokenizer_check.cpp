// Tokenizer check for the Mistral 5 Nano extension.
//
//   mistral5_nano_tokenizer_check [MODEL.gguf REFERENCE.tsv]
//
// Always runs the pre-tokenizer and a miniature vocabulary through fixed
// cases. With a model and a reference file from tools/tokenizer/llama_tok_ref
// it also compares every reference line: ids must match exactly, and the
// rendered bytes (with and without special tokens) must match llama.cpp's.
// Only the tokenizer metadata of the model is read. CPU only.
#include <gufo/ext/gguf_reader.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer.hpp"

namespace {

namespace text = gufo::models::mistral5_nano::text;

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

std::string Join(const std::vector<std::string>& parts) {
  std::string out;
  for (const auto& p : parts) out += "[" + p + "]";
  return out;
}

std::vector<std::string> Chunks(const std::string& s) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  for (const std::size_t len : text::PretokenizeTekkenNum3(s)) {
    out.push_back(s.substr(pos, len));
    pos += len;
  }
  Expect(pos == s.size(), "chunks cover the text: " + s);
  return out;
}

void ExpectChunks(const std::string& s, const std::vector<std::string>& want) {
  const auto got = Chunks(s);
  Expect(got == want, "split of \"" + s + "\": got " + Join(got) + " want " +
                          Join(want));
}

void PretokenizerCases() {
  // Digits group in threes from the right of each run.
  ExpectChunks("1", {"1"});
  ExpectChunks("12", {"12"});
  ExpectChunks("123", {"123"});
  ExpectChunks("1234", {"1", "234"});
  ExpectChunks("12345", {"12", "345"});
  ExpectChunks("1234567", {"1", "234", "567"});
  ExpectChunks("1234.5678", {"1", "234", ".", "5", "678"});
  ExpectChunks("x1234y", {"x", "1", "234", "y"});
  // Words take one leading non-letter; case changes split after capitals.
  ExpectChunks("Hello world", {"Hello", " world"});
  ExpectChunks("HTTPServer", {"HTTPServer"});
  ExpectChunks("camelCase", {"camel", "Case"});
  ExpectChunks("ABC", {"ABC"});
  ExpectChunks("(foo)", {"(foo", ")"});
  ExpectChunks("[INST]", {"[INST", "]"});
  // Punctuation runs keep following line breaks and slashes.
  ExpectChunks("a.\n\nb", {"a", ".\n\n", "b"});
  ExpectChunks(" !!/\nx", {" !!/\n", "x"});
  // White space: up to the last line break, else all but the last space
  // before a word.
  ExpectChunks("a  \n  b", {"a", "  \n", " ", " b"});
  ExpectChunks("a    b", {"a", "   ", " b"});
  ExpectChunks("a   ", {"a", "   "});
  ExpectChunks("\n\n\n", {"\n\n\n"});
  // Non-ASCII letters join words in either case; marks attach.
  ExpectChunks("\xC3\x89" "cole \xC3\xA9t\xC3\x89", {"\xC3\x89" "cole", " \xC3\xA9t\xC3\x89"});
  ExpectChunks("e\xCC\x81!", {"e\xCC\x81", "!"});
}

void MiniVocabularyCases() {
  // Stored text is GPT-2 byte-encoded: "\xC4\xA0" (U+0120) stands for space.
  text::TokenizerData data;
  data.tokens = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "a",  "b",
                 "c",     "\xC4\xA0", "ab", "abc", "\xC4\xA0" "a", "1", "2",
                 "12",    "[",    "]",  "I",  "N",   "S",  "T", "/", "<", ">", "s"};
  data.token_types.assign(data.tokens.size(), text::kTokenNormal);
  for (int i = 0; i < 5; ++i) data.token_types[i] = text::kTokenControl;
  data.merges = {"a b", "ab c", "\xC4\xA0 a", "1 2"};
  data.bos_id = 1;
  data.eos_id = 2;
  data.add_bos = true;
  std::string error;
  auto tok = text::Tokenizer::Build(data, &error);
  Expect(tok.has_value(), "mini vocabulary builds: " + error);
  if (!tok) return;
  using Ids = std::vector<std::int32_t>;
  Expect(tok->Tokenize("abc", false, false) == Ids({10}), "whole chunk token");
  Expect(tok->Tokenize("abcb", false, false) == Ids({10, 6}), "merge order");
  Expect(tok->Tokenize("ab ab", false, false) == Ids({9, 8, 9}),
         "chunk \" ab\" merges space+a before a+b");
  Expect(tok->Tokenize("12", true, false) == Ids({1, 14}), "bos and digits");
  Expect(tok->Tokenize("[INST]a[/INST]", false, true) == Ids({3, 5, 4}),
         "control tokens parsed");
  Expect(tok->Tokenize("[INST]", false, false) ==
             Ids({15, 17, 18, 19, 20, 16}),
         "control text stays text without parse_special");
  Expect(tok->Tokenize("[/INST][INST]", false, true) == Ids({4, 3}),
         "adjacent control tokens");
  const Ids ids = tok->Tokenize("[INST]ab c[/INST]", true, true);
  Expect(tok->Detokenize(ids, true) == "<s>[INST]ab c[/INST]",
         "render with specials");
  Expect(tok->Detokenize(ids, false) == "ab c", "render without specials");

  data.token_types.pop_back();
  Expect(!text::Tokenizer::Build(data, &error).has_value(),
         "token type count mismatch is rejected");
}

std::string FromHex(const std::string& hex) {
  std::string out;
  if (hex == "-") return out;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
  return out;
}

std::string Show(const std::vector<std::int32_t>& ids) {
  std::string out;
  for (const auto id : ids) out += std::to_string(id) + " ";
  return out;
}

int ReferenceCases(const char* model_path, const char* reference_path) {
  std::string error;
  gufo::core::GgufOpenOptions options;
  options.allow_unsized_tensors = true;
  const auto reader =
      gufo::core::GgufReader::OpenFile(model_path, &error, options);
  if (!reader) {
    std::fprintf(stderr, "cannot open %s: %s\n", model_path, error.c_str());
    return 1;
  }
  auto tok = text::Tokenizer::Load(*reader, &error);
  if (!tok) {
    std::fprintf(stderr, "cannot load tokenizer: %s\n", error.c_str());
    return 1;
  }
  std::ifstream in(reference_path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", reference_path);
    return 1;
  }
  std::size_t lines = 0, id_ok = 0, special_ok = 0, plain_ok = 0;
  std::size_t tokens = 0;
  std::string smallest;  // hex of the shortest text with wrong ids
  int smallest_flags = 0;
  std::string line;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream row(line);
    for (std::string cell; std::getline(row, cell, '\t');) f.push_back(cell);
    if (f.size() != 5) continue;
    ++lines;
    const std::string input = FromHex(f[0]);
    const int flags = std::atoi(f[1].c_str());
    std::vector<std::int32_t> want;
    if (f[2] != "-") {
      std::stringstream ids(f[2]);
      for (std::int32_t id; ids >> id;) want.push_back(id);
    }
    const auto got = tok->Tokenize(input, (flags & 2) != 0, (flags & 1) != 0);
    tokens += want.size();
    if (got == want) {
      ++id_ok;
    } else {
      if (id_ok + 5 > lines) {
        std::fprintf(stderr, "ids differ for %s flags %d\n  got  %s\n  want %s\n",
                     f[0].c_str(), flags, Show(got).c_str(),
                     Show(want).c_str());
      }
      if (smallest.empty() || f[0].size() < smallest.size()) {
        smallest = f[0];
        smallest_flags = flags;
      }
    }
    // Rendering is checked on the reference ids, independent of the above.
    if (tok->Detokenize(want, true) == FromHex(f[3])) ++special_ok;
    if (tok->Detokenize(want, false) == FromHex(f[4])) ++plain_ok;
  }
  std::printf("vocabulary %zu\n", tok->size());
  std::printf("reference lines %zu tokens %zu\n", lines, tokens);
  std::printf("ids exact %zu/%zu\n", id_ok, lines);
  std::printf("render with specials %zu/%zu\n", special_ok, lines);
  std::printf("render without specials %zu/%zu\n", plain_ok, lines);
  if (!smallest.empty()) {
    std::printf("smallest id mismatch %s flags %d\n", smallest.c_str(),
                smallest_flags);
  }
  return (lines > 0 && id_ok == lines && special_ok == lines &&
          plain_ok == lines)
             ? 0
             : 1;
}

}  // namespace

int main(int argc, char** argv) {
  PretokenizerCases();
  MiniVocabularyCases();
  if (failures > 0) {
    std::fprintf(stderr, "%d fixed case(s) failed\n", failures);
    return 1;
  }
  std::printf("fixed cases ok\n");
  if (argc == 3) {
    return ReferenceCases(argv[1], argv[2]);
  }
  if (argc != 1) {
    std::fprintf(stderr,
                 "usage: mistral5_nano_tokenizer_check [MODEL.gguf REF.tsv]\n");
    return 2;
  }
  return 0;
}
