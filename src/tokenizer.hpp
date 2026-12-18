// Byte-level BPE tokenizer of Mistral 5 Nano (`tokenizer.ggml.model = gpt2`,
// `tokenizer.ggml.pre = tekken-num3`). Behavioural reference: llama.cpp.
#ifndef MISTRAL5_NANO_TOKENIZER_HPP_
#define MISTRAL5_NANO_TOKENIZER_HPP_

#include <gufo/ext/gguf_reader.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::models::mistral5_nano::text {

/// GGUF token types.
inline constexpr std::int32_t kTokenNormal = 1;
inline constexpr std::int32_t kTokenUnknown = 2;
inline constexpr std::int32_t kTokenControl = 3;
inline constexpr std::int32_t kTokenUserDefined = 4;

/// The tokenizer metadata of a GGUF, as stored.
struct TokenizerData {
  std::vector<std::string> tokens;        // GPT-2 byte-encoded text
  std::vector<std::int32_t> token_types;  // one per token
  std::vector<std::string> merges;        // "left right", best first
  std::int32_t bos_id{-1};
  std::int32_t eos_id{-1};
  bool add_bos{false};
  bool add_eos{false};
};

/// Splits `text` (valid UTF-8) into pre-tokenizer chunks, returned as byte
/// lengths that sum to `text.size()`. Exposed for tests.
[[nodiscard]] std::vector<std::size_t> PretokenizeTekkenNum3(
    std::string_view text);

class Tokenizer {
 public:
  Tokenizer(Tokenizer&&) noexcept = default;
  Tokenizer& operator=(Tokenizer&&) noexcept = default;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  /// Reads the tokenizer metadata of `reader`. Empty with `*error` set when a
  /// key is missing or the tokenizer is not `gpt2` / `tekken-num3`.
  [[nodiscard]] static std::optional<Tokenizer> Load(
      const core::GgufReader& reader, std::string* error);

  /// Builds from already-read metadata.
  [[nodiscard]] static std::optional<Tokenizer> Build(TokenizerData data,
                                                      std::string* error);

  /// Text to ids. `add_special` prepends BOS / appends EOS as the model asks;
  /// `parse_special` turns the text of control tokens into their ids (text of
  /// user-defined tokens always is). Invalid UTF-8 bytes tokenize as U+FFFD.
  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text,
                                                   bool add_special,
                                                   bool parse_special) const;

  /// Bytes of one token; empty for control and unknown tokens unless
  /// `special`. May end inside a UTF-8 sequence.
  [[nodiscard]] std::string_view Piece(std::int32_t id,
                                       bool special) const noexcept;

  /// Concatenated pieces of `ids`.
  [[nodiscard]] std::string Detokenize(std::span<const std::int32_t> ids,
                                       bool special) const;

  /// Id of the token whose bytes are exactly `bytes`, or -1.
  [[nodiscard]] std::int32_t Find(std::string_view bytes) const noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return pieces_.size(); }
  [[nodiscard]] std::int32_t bos_id() const noexcept { return bos_id_; }
  [[nodiscard]] std::int32_t eos_id() const noexcept { return eos_id_; }
  [[nodiscard]] bool IsControl(std::int32_t id) const noexcept;

 private:
  Tokenizer() = default;

  struct Special {
    std::int32_t id;
    bool control;  // parsed only with parse_special
  };
  struct TrieNode {
    std::int32_t next[256];
    std::int32_t special{-1};  // index into specials_
    TrieNode() {
      for (auto& n : next) n = -1;
    }
  };

  void EncodeWord(std::string_view word, std::vector<std::int32_t>* out) const;
  void EncodeText(std::string_view text, std::vector<std::int32_t>* out) const;

  std::vector<std::string> pieces_;  // raw bytes; literal text for specials
  std::vector<std::int32_t> types_;
  std::unordered_map<std::string_view, std::int32_t> by_bytes_;
  std::unordered_map<std::string, std::int32_t> ranks_;  // key: RankKey()
  std::vector<Special> specials_;  // longest text first
  std::vector<TrieNode> trie_;
  std::int32_t byte_ids_[256];
  std::int32_t bos_id_{-1};
  std::int32_t eos_id_{-1};
  bool add_bos_{false};
  bool add_eos_{false};
};

}  // namespace gufo::models::mistral5_nano::text

#endif  // MISTRAL5_NANO_TOKENIZER_HPP_
