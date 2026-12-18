#include "tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <queue>
#include <variant>

#include "unicode_classes.hpp"

namespace gufo::models::mistral5_nano::text {

namespace {

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

// ---- UTF-8 ----------------------------------------------------------------

// Decodes one code point the way llama.cpp does: overlong forms and values
// past U+10FFFF are invalid, surrogates are not. An invalid lead byte
// consumes one byte and yields U+FFFD.
struct Decoded {
  std::uint32_t cpt;
  std::uint8_t length;
  bool valid;
};

Decoded DecodeUtf8(std::string_view s, std::size_t pos) noexcept {
  const auto byte = [&](std::size_t i) {
    return static_cast<std::uint8_t>(s[pos + i]);
  };
  const auto cont = [&](std::size_t i) { return (byte(i) & 0xC0) == 0x80; };
  const Decoded bad{0xFFFD, 1, false};
  const std::uint8_t b0 = byte(0);
  if (b0 < 0x80) {
    return {b0, 1, true};
  }
  if ((b0 & 0x40) == 0) {
    return bad;
  }
  if ((b0 & 0x20) == 0) {
    if (pos + 1 >= s.size() || !cont(1)) {
      return bad;
    }
    const std::uint32_t c = ((b0 & 0x1Fu) << 6) | (byte(1) & 0x3Fu);
    return c < 0x80 ? bad : Decoded{c, 2, true};
  }
  if ((b0 & 0x10) == 0) {
    if (pos + 2 >= s.size() || !cont(1) || !cont(2)) {
      return bad;
    }
    const std::uint32_t c = ((b0 & 0x0Fu) << 12) | ((byte(1) & 0x3Fu) << 6) |
                            (byte(2) & 0x3Fu);
    return c < 0x800 ? bad : Decoded{c, 3, true};
  }
  if ((b0 & 0x08) == 0) {
    if (pos + 3 >= s.size() || !cont(1) || !cont(2) || !cont(3)) {
      return bad;
    }
    const std::uint32_t c = ((b0 & 0x07u) << 18) | ((byte(1) & 0x3Fu) << 12) |
                            ((byte(2) & 0x3Fu) << 6) | (byte(3) & 0x3Fu);
    return (c < 0x10000 || c > 0x10FFFF) ? bad : Decoded{c, 4, true};
  }
  return bad;
}

// ---- GPT-2 byte encoding --------------------------------------------------

// Code point that stands for each byte in the stored vocabulary: printable
// Latin-1 maps to itself, everything else to U+0100 onwards.
struct ByteMap {
  std::uint32_t to_cpt[256];
  int from_cpt[0x200];
  ByteMap() {
    for (auto& v : from_cpt) v = -1;
    bool self[256] = {};
    for (int c = 0x21; c <= 0x7E; ++c) self[c] = true;
    for (int c = 0xA1; c <= 0xAC; ++c) self[c] = true;
    for (int c = 0xAE; c <= 0xFF; ++c) self[c] = true;
    std::uint32_t next = 256;
    for (int c = 0; c < 256; ++c) {
      to_cpt[c] = self[c] ? static_cast<std::uint32_t>(c) : next++;
      from_cpt[to_cpt[c]] = c;
    }
  }
};

const ByteMap& Bytes() {
  static const ByteMap map;
  return map;
}

// Stored token text to raw bytes; false when a character is not a byte code.
bool DecodeStored(std::string_view stored, std::string* raw) {
  raw->clear();
  const ByteMap& map = Bytes();
  for (std::size_t pos = 0; pos < stored.size();) {
    const Decoded d = DecodeUtf8(stored, pos);
    if (!d.valid || d.cpt >= 0x200 || map.from_cpt[d.cpt] < 0) {
      return false;
    }
    raw->push_back(static_cast<char>(map.from_cpt[d.cpt]));
    pos += d.length;
  }
  return true;
}

std::string RankKey(std::string_view left, std::string_view right) {
  std::string key;
  key.reserve(left.size() + right.size() + 4);
  const auto n = static_cast<std::uint32_t>(left.size());
  key.append(reinterpret_cast<const char*>(&n), sizeof(n));
  key.append(left);
  key.append(right);
  return key;
}

// ---- Pre-tokenizer ----------------------------------------------------------

// One code point of the text being split.
struct Unit {
  std::uint8_t cls;    // CharClass
  char ascii;          // the character, or 0 when not ASCII
  std::uint8_t bytes;  // encoded length
};

bool IsLetter(const Unit& u) { return u.cls == kLetter; }
bool IsNumber(const Unit& u) { return u.cls == kNumber; }
bool IsSpace(const Unit& u) { return u.cls == kSpace; }
bool IsBreak(const Unit& u) { return u.ascii == '\r' || u.ascii == '\n'; }
// [^\r\n\p{L}\p{N}]
bool IsLead(const Unit& u) {
  return !IsBreak(u) && !IsLetter(u) && !IsNumber(u);
}
// (?=[\p{L}\p{M}])[^a-z] and (?=[\p{L}\p{M}])[^A-Z]: llama.cpp's stand-ins for
// "not lowercase" and "not uppercase" tell case apart for ASCII only.
bool IsUpperish(const Unit& u) {
  return (u.cls == kLetter || u.cls == kMark) &&
         !(u.ascii >= 'a' && u.ascii <= 'z');
}
bool IsLowerish(const Unit& u) {
  return (u.cls == kLetter || u.cls == kMark) &&
         !(u.ascii >= 'A' && u.ascii <= 'Z');
}
// [^\s\p{L}\p{N}]
bool IsSymbol(const Unit& u) {
  return !IsSpace(u) && !IsLetter(u) && !IsNumber(u);
}

class Splitter {
 public:
  explicit Splitter(const std::vector<Unit>& units) : u_(units) {}

  // Length in code points of the match starting at `p`, 0 for none. Tries
  // the alternatives of the expression in order, as a backtracking matcher
  // does.
  std::size_t Match(std::size_t p) {
    const std::size_t n = u_.size();
    // upper* lower+ , optionally led by one non-letter.
    if (IsLead(u_[p]) && p + 1 < n) {
      if (const std::size_t r = Word(p + 1)) return 1 + r;
    }
    if (const std::size_t r = Word(p)) return r;
    // upper+ lower*
    if (IsLead(u_[p]) && p + 1 < n) {
      if (const std::size_t r = Caps(p + 1)) return 1 + r;
    }
    if (const std::size_t r = Caps(p)) return r;
    // Digits, in groups of three counted from the end of the run.
    if (IsNumber(u_[p])) {
      if (p >= digits_end_) {
        digits_end_ = p;
        while (digits_end_ < n && IsNumber(u_[digits_end_])) ++digits_end_;
      }
      const std::size_t rest = (digits_end_ - p) % 3;
      return rest == 0 ? 3 : rest;
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
      std::size_t q = p;
      if (u_[q].ascii == ' ') ++q;
      const std::size_t start = q;
      while (q < n && IsSymbol(u_[q])) ++q;
      if (q > start) {
        while (q < n && (IsBreak(u_[q]) || u_[q].ascii == '/')) ++q;
        return q - p;
      }
    }
    if (!IsSpace(u_[p])) {
      return 0;
    }
    std::size_t end = p;
    std::size_t last_break = n;
    while (end < n && IsSpace(u_[end])) {
      if (IsBreak(u_[end])) last_break = end;
      ++end;
    }
    // \s*[\r\n]+
    if (last_break != n) return last_break + 1 - p;
    // \s+(?!\S)
    if (end == n) return end - p;
    if (end - p >= 2) return end - p - 1;
    // \s+
    return end - p;
  }

 private:
  std::size_t Word(std::size_t q) const {
    const std::size_t n = u_.size();
    std::size_t upper = 0;
    while (q + upper < n && IsUpperish(u_[q + upper])) ++upper;
    for (std::size_t k = upper;; --k) {
      std::size_t lower = 0;
      while (q + k + lower < n && IsLowerish(u_[q + k + lower])) ++lower;
      if (lower > 0) return k + lower;
      if (k == 0) return 0;
    }
  }
  std::size_t Caps(std::size_t q) const {
    const std::size_t n = u_.size();
    std::size_t len = 0;
    while (q + len < n && IsUpperish(u_[q + len])) ++len;
    if (len == 0) return 0;
    while (q + len < n && IsLowerish(u_[q + len])) ++len;
    return len;
  }

  const std::vector<Unit>& u_;
  std::size_t digits_end_{0};
};

// Splits `units` into chunk lengths in bytes.
std::vector<std::size_t> Split(const std::vector<Unit>& units) {
  std::vector<std::size_t> chunks;
  Splitter splitter(units);
  std::size_t gap = 0;  // bytes no alternative matched
  for (std::size_t p = 0; p < units.size();) {
    const std::size_t len = splitter.Match(p);
    if (len == 0) {
      gap += units[p].bytes;
      ++p;
      continue;
    }
    if (gap > 0) {
      chunks.push_back(gap);
      gap = 0;
    }
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < len; ++i) bytes += units[p + i].bytes;
    chunks.push_back(bytes);
    p += len;
  }
  if (gap > 0) chunks.push_back(gap);
  return chunks;
}

void AppendUtf8(std::uint32_t cpt, std::string* out) {
  if (cpt < 0x80) {
    out->push_back(static_cast<char>(cpt));
  } else if (cpt < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cpt >> 6)));
    out->push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  } else if (cpt < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cpt >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cpt >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cpt >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  }
}

// Decodes `text` into units and the bytes they stand for (`text` itself with
// each invalid byte replaced by U+FFFD).
void Decode(std::string_view text, std::vector<Unit>* units,
            std::string* bytes) {
  units->clear();
  units->reserve(text.size());
  bytes->clear();
  bytes->reserve(text.size());
  for (std::size_t pos = 0; pos < text.size();) {
    const Decoded d = DecodeUtf8(text, pos);
    const std::size_t before = bytes->size();
    if (d.valid) {
      bytes->append(text.substr(pos, d.length));
    } else {
      AppendUtf8(d.cpt, bytes);
    }
    units->push_back(Unit{static_cast<std::uint8_t>(ClassOf(d.cpt)),
                          d.cpt < 0x80 ? static_cast<char>(d.cpt) : '\0',
                          static_cast<std::uint8_t>(bytes->size() - before)});
    pos += d.length;
  }
}

}  // namespace

CharClass ClassOf(std::uint32_t cpt) noexcept {
  if (cpt >= 0x110000) {
    return kOther;
  }
  std::size_t lo = 0;
  std::size_t hi = kClassRunCount;
  while (hi - lo > 1) {
    const std::size_t mid = (lo + hi) / 2;
    if (kClassRuns[mid].first <= cpt) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return static_cast<CharClass>(kClassRuns[lo].cls);
}

std::vector<std::size_t> PretokenizeTekkenNum3(std::string_view text) {
  std::vector<Unit> units;
  std::string bytes;
  Decode(text, &units, &bytes);
  return Split(units);
}

// ---- Construction -----------------------------------------------------------

std::optional<Tokenizer> Tokenizer::Load(const core::GgufReader& reader,
                                         std::string* error) {
  const auto fail = [&](std::string message) -> std::optional<Tokenizer> {
    Fail(error, std::move(message));
    return std::nullopt;
  };
  if (reader.GetMetadataString("tokenizer.ggml.model").value_or("") != "gpt2") {
    return fail("tokenizer.ggml.model is not gpt2");
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre").value_or("") !=
      "tekken-num3") {
    return fail("tokenizer.ggml.pre is not tekken-num3");
  }
  TokenizerData data;
  const auto strings = [&](std::string_view key,
                           std::vector<std::string>* out) {
    const auto* meta = reader.FindMetadata(key);
    if (meta == nullptr) return false;
    const auto* s = std::get_if<std::vector<std::string_view>>(&meta->value);
    if (s == nullptr) return false;
    out->assign(s->begin(), s->end());
    return true;
  };
  if (!strings("tokenizer.ggml.tokens", &data.tokens)) {
    return fail("tokenizer.ggml.tokens is missing or not a string array");
  }
  if (!strings("tokenizer.ggml.merges", &data.merges)) {
    return fail("tokenizer.ggml.merges is missing or not a string array");
  }
  const auto* types = reader.FindMetadata("tokenizer.ggml.token_type");
  const auto* values =
      types == nullptr ? nullptr
                       : std::get_if<std::vector<std::int64_t>>(&types->value);
  if (values == nullptr) {
    return fail("tokenizer.ggml.token_type is missing or not an integer array");
  }
  data.token_types.reserve(values->size());
  for (const std::int64_t v : *values) {
    if (v < 0 || v > std::numeric_limits<std::int32_t>::max()) {
      return fail("tokenizer.ggml.token_type holds an invalid value");
    }
    data.token_types.push_back(static_cast<std::int32_t>(v));
  }
  const auto id = [&](std::string_view key) -> std::int32_t {
    const auto v = reader.GetMetadataUint32(key);
    return v ? static_cast<std::int32_t>(*v) : -1;
  };
  data.bos_id = id("tokenizer.ggml.bos_token_id");
  data.eos_id = id("tokenizer.ggml.eos_token_id");
  // llama.cpp turns BOS on for this pre-tokenizer; the file may override.
  data.add_bos =
      reader.GetMetadataBool("tokenizer.ggml.add_bos_token").value_or(true);
  data.add_eos =
      reader.GetMetadataBool("tokenizer.ggml.add_eos_token").value_or(false);
  return Build(std::move(data), error);
}

std::optional<Tokenizer> Tokenizer::Build(TokenizerData data,
                                          std::string* error) {
  const auto fail = [&](std::string message) -> std::optional<Tokenizer> {
    Fail(error, std::move(message));
    return std::nullopt;
  };
  const std::size_t n = data.tokens.size();
  if (n == 0 || n > static_cast<std::size_t>(
                        std::numeric_limits<std::int32_t>::max())) {
    return fail("tokenizer has no tokens");
  }
  if (data.token_types.size() != n) {
    return fail("tokenizer.ggml.token_type has " +
                std::to_string(data.token_types.size()) + " entries for " +
                std::to_string(n) + " tokens");
  }
  const auto valid_id = [&](std::int32_t id) {
    return id >= 0 && static_cast<std::size_t>(id) < n;
  };
  if ((data.add_bos && !valid_id(data.bos_id)) ||
      (data.add_eos && !valid_id(data.eos_id))) {
    return fail("tokenizer asks for a BOS or EOS token it does not name");
  }

  Tokenizer t;
  t.types_ = std::move(data.token_types);
  t.bos_id_ = data.bos_id;
  t.eos_id_ = data.eos_id;
  t.add_bos_ = data.add_bos;
  t.add_eos_ = data.add_eos;
  t.pieces_.resize(n);
  for (auto& b : t.byte_ids_) b = -1;

  std::string raw;
  std::vector<bool> decodes(n, false);
  for (std::size_t i = 0; i < n; ++i) {
    decodes[i] = DecodeStored(data.tokens[i], &raw);
    const std::int32_t type = t.types_[i];
    const bool literal = type == kTokenControl || type == kTokenUnknown ||
                         type == kTokenUserDefined;
    // Special tokens render as their literal text. A normal token whose text
    // is not byte-encoded cannot be produced or rendered faithfully.
    t.pieces_[i] = (literal || !decodes[i]) ? data.tokens[i] : raw;
  }
  // pieces_ no longer changes: the views below stay valid, moves included.
  // A chunk is looked up by its bytes among all tokens, special ones too (as
  // llama.cpp does by byte-encoded text). A special token takes part only
  // when its literal text and its decoded bytes agree, which holds for plain
  // printable ASCII.
  t.by_bytes_.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!decodes[i]) continue;
    if (t.types_[i] != kTokenNormal) {
      DecodeStored(data.tokens[i], &raw);
      if (raw != t.pieces_[i]) continue;
    }
    t.by_bytes_.emplace(t.pieces_[i], static_cast<std::int32_t>(i));
  }
  for (int b = 0; b < 256; ++b) {
    const char c = static_cast<char>(b);
    t.byte_ids_[b] = t.Find(std::string_view(&c, 1));
  }

  t.ranks_.reserve(data.merges.size());
  std::string left;
  std::string right;
  for (std::size_t i = 0; i < data.merges.size(); ++i) {
    const std::string& merge = data.merges[i];
    // The separator is the first space after the first character.
    const std::size_t sep = merge.empty() ? std::string::npos
                                          : merge.find(' ', 1);
    if (sep == std::string::npos) continue;
    if (!DecodeStored(std::string_view(merge).substr(0, sep), &left) ||
        !DecodeStored(std::string_view(merge).substr(sep + 1), &right)) {
      continue;
    }
    t.ranks_.emplace(RankKey(left, right), static_cast<std::int32_t>(i));
  }

  // Special tokens, longest text first (ties: lower id first), and a trie of
  // their texts.
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t type = t.types_[i];
    if (type != kTokenControl && type != kTokenUnknown &&
        type != kTokenUserDefined) {
      continue;
    }
    if (t.pieces_[i].empty()) continue;
    t.specials_.push_back(
        Special{static_cast<std::int32_t>(i), type != kTokenUserDefined});
  }
  std::stable_sort(t.specials_.begin(), t.specials_.end(),
                   [&](const Special& a, const Special& b) {
                     return t.pieces_[a.id].size() > t.pieces_[b.id].size();
                   });
  t.trie_.emplace_back();
  for (std::size_t s = 0; s < t.specials_.size(); ++s) {
    std::int32_t node = 0;
    for (const char c : t.pieces_[t.specials_[s].id]) {
      const auto b = static_cast<std::uint8_t>(c);
      if (t.trie_[node].next[b] < 0) {
        t.trie_[node].next[b] = static_cast<std::int32_t>(t.trie_.size());
        t.trie_.emplace_back();
      }
      node = t.trie_[node].next[b];
    }
    if (t.trie_[node].special < 0) {
      t.trie_[node].special = static_cast<std::int32_t>(s);
    }
  }
  return t;
}

// ---- Lookup -----------------------------------------------------------------

std::int32_t Tokenizer::Find(std::string_view bytes) const noexcept {
  const auto found = by_bytes_.find(bytes);
  return found == by_bytes_.end() ? -1 : found->second;
}

bool Tokenizer::IsControl(std::int32_t id) const noexcept {
  if (id < 0 || static_cast<std::size_t>(id) >= types_.size()) return false;
  return types_[id] == kTokenControl || types_[id] == kTokenUnknown;
}

std::string_view Tokenizer::Piece(std::int32_t id, bool special) const noexcept {
  if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size()) return {};
  if (!special && IsControl(id)) return {};
  return pieces_[id];
}

std::string Tokenizer::Detokenize(std::span<const std::int32_t> ids,
                                  bool special) const {
  std::string out;
  for (const std::int32_t id : ids) {
    out.append(Piece(id, special));
  }
  return out;
}

// ---- Encoding ---------------------------------------------------------------

void Tokenizer::EncodeWord(std::string_view word,
                           std::vector<std::int32_t>* out) const {
  // A chunk that is itself a token is never split.
  if (const std::int32_t whole = Find(word); whole >= 0) {
    out->push_back(whole);
    return;
  }
  // Byte-level BPE: repeatedly merge the adjacent pair with the best rank,
  // leftmost first.
  struct Symbol {
    std::uint32_t start;
    std::uint32_t size;  // 0 once merged away
    std::int32_t prev;
    std::int32_t next;
  };
  struct Pair {
    std::int32_t rank;
    std::int32_t left;
    std::int32_t right;
    std::uint32_t size;
    bool operator>(const Pair& o) const {
      return rank > o.rank || (rank == o.rank && left > o.left);
    }
  };
  const auto count = static_cast<std::int32_t>(word.size());
  std::vector<Symbol> symbols(word.size());
  for (std::int32_t i = 0; i < count; ++i) {
    symbols[i] = Symbol{static_cast<std::uint32_t>(i), 1, i - 1,
                        i + 1 < count ? i + 1 : -1};
  }
  std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> queue;
  const auto text = [&](const Symbol& s) { return word.substr(s.start, s.size); };
  const auto push = [&](std::int32_t left, std::int32_t right) {
    if (left < 0 || right < 0) return;
    const auto found =
        ranks_.find(RankKey(text(symbols[left]), text(symbols[right])));
    if (found == ranks_.end()) return;
    queue.push(Pair{found->second, left, right,
                    symbols[left].size + symbols[right].size});
  };
  for (std::int32_t i = 1; i < count; ++i) push(i - 1, i);
  while (!queue.empty()) {
    const Pair pair = queue.top();
    queue.pop();
    Symbol& left = symbols[pair.left];
    Symbol& right = symbols[pair.right];
    if (left.size == 0 || right.size == 0 ||
        left.size + right.size != pair.size) {
      continue;  // stale
    }
    left.size += right.size;
    right.size = 0;
    left.next = right.next;
    if (right.next >= 0) symbols[right.next].prev = pair.left;
    push(left.prev, pair.left);
    push(pair.left, left.next);
  }
  for (const Symbol& s : symbols) {
    if (s.size == 0) continue;
    const std::string_view piece = text(s);
    if (const std::int32_t id = Find(piece); id >= 0) {
      out->push_back(id);
      continue;
    }
    for (const char c : piece) {
      const std::int32_t id = byte_ids_[static_cast<std::uint8_t>(c)];
      if (id >= 0) out->push_back(id);
    }
  }
}

void Tokenizer::EncodeText(std::string_view text,
                           std::vector<std::int32_t>* out) const {
  if (text.empty()) return;
  std::vector<Unit> units;
  std::string bytes;
  Decode(text, &units, &bytes);
  std::size_t pos = 0;
  for (const std::size_t len : Split(units)) {
    EncodeWord(std::string_view(bytes).substr(pos, len), out);
    pos += len;
  }
}

std::vector<std::int32_t> Tokenizer::Tokenize(std::string_view text,
                                              bool add_special,
                                              bool parse_special) const {
  std::vector<std::int32_t> out;
  if (add_special && add_bos_) out.push_back(bos_id_);

  // Every occurrence of a special token's text, then claim them longest
  // token first, left to right, skipping any that overlap an earlier claim.
  struct Hit {
    std::uint32_t special;  // index into specials_: the claim order
    std::size_t pos;
  };
  std::vector<Hit> hits;
  if (!specials_.empty()) {
    for (std::size_t p = 0; p < text.size(); ++p) {
      std::int32_t node = 0;
      for (std::size_t q = p; q < text.size(); ++q) {
        node = trie_[node].next[static_cast<std::uint8_t>(text[q])];
        if (node < 0) break;
        const std::int32_t s = trie_[node].special;
        if (s >= 0 && (parse_special || !specials_[s].control)) {
          hits.push_back(Hit{static_cast<std::uint32_t>(s), p});
        }
      }
    }
  }
  std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
    return a.special < b.special || (a.special == b.special && a.pos < b.pos);
  });
  std::vector<std::pair<std::size_t, std::uint32_t>> claims;  // pos, special
  if (!hits.empty()) {
    std::vector<bool> taken(text.size(), false);
    for (const Hit& hit : hits) {
      const std::size_t len = pieces_[specials_[hit.special].id].size();
      bool free = true;
      for (std::size_t i = 0; i < len && free; ++i) free = !taken[hit.pos + i];
      if (!free) continue;
      for (std::size_t i = 0; i < len; ++i) taken[hit.pos + i] = true;
      claims.emplace_back(hit.pos, hit.special);
    }
    std::sort(claims.begin(), claims.end());
  }
  std::size_t pos = 0;
  for (const auto& [at, special] : claims) {
    EncodeText(text.substr(pos, at - pos), &out);
    out.push_back(specials_[special].id);
    pos = at + pieces_[specials_[special].id].size();
  }
  EncodeText(text.substr(pos), &out);

  if (add_special && add_eos_) out.push_back(eos_id_);
  return out;
}

}  // namespace gufo::models::mistral5_nano::text
