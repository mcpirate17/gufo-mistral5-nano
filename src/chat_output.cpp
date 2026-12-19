#include "chat_output.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <exception>
#include <optional>

namespace gufo::models::mistral5_nano::text {

namespace {

constexpr std::size_t kNpos = std::string_view::npos;

bool IsSpace(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

std::size_t SkipSpace(std::string_view text, std::size_t at) {
  while (at < text.size() && IsSpace(text[at])) ++at;
  return at;
}

// End of the JSON string whose opening quote is at `at` (just past the
// closing quote), or npos when the text ends first.
std::size_t StringEnd(std::string_view text, std::size_t at) {
  for (std::size_t i = at + 1; i < text.size(); ++i) {
    if (text[i] == '\\') {
      ++i;
    } else if (text[i] == '"') {
      return i + 1;
    }
  }
  return kNpos;
}

enum class Scan { kDone, kOpen, kBad };

// Finds the end of the JSON value starting at `at` without validating it.
// kOpen: the text ends inside the value. kBad: no value can start here.
// A bare scalar ends at a delimiter, so one that reaches the end of the text
// is kOpen unless `final`.
Scan ValueEnd(std::string_view text, std::size_t at, bool final,
              std::size_t* end) {
  if (at >= text.size()) return final ? Scan::kBad : Scan::kOpen;
  const char c = text[at];
  if (c == '"') {
    *end = StringEnd(text, at);
    return *end == kNpos ? Scan::kOpen : Scan::kDone;
  }
  if (c == '{' || c == '[') {
    std::size_t depth = 0;
    for (std::size_t i = at; i < text.size(); ++i) {
      const char d = text[i];
      if (d == '"') {
        i = StringEnd(text, i);
        if (i == kNpos) return Scan::kOpen;
        --i;
      } else if (d == '{' || d == '[') {
        ++depth;
      } else if (d == '}' || d == ']') {
        if (--depth == 0) {
          *end = i + 1;
          return Scan::kDone;
        }
      }
    }
    return Scan::kOpen;
  }
  if (c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n') {
    std::size_t i = at;
    while (i < text.size() && !IsSpace(text[i]) && text[i] != ',' &&
           text[i] != '}' && text[i] != ']' && text[i] != '[') {
      ++i;
    }
    if (i == text.size() && !final) return Scan::kOpen;
    *end = i;
    return Scan::kDone;
  }
  return Scan::kBad;
}

std::optional<json::Value> TryParse(std::string_view text) {
  try {
    return json::parse(text);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

// The decoded prefix of a JSON string that is still open (`text` starts
// after the opening quote). An escape or UTF-8 sequence cut by the end is
// left out. Empty optional: the prefix is already malformed.
std::optional<std::string> OpenStringPrefix(std::string_view text) {
  std::size_t end = text.size();
  // drop a trailing incomplete escape
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\') continue;
    const std::size_t need = i + 1 < text.size() && text[i + 1] == 'u' ? 6 : 2;
    if (i + need > text.size()) {
      end = i;
      break;
    }
    // a high surrogate waits for its pair
    if (need == 6 && (text[i + 2] == 'd' || text[i + 2] == 'D') &&
        (text[i + 3] == '8' || text[i + 3] == '9' || text[i + 3] == 'a' ||
         text[i + 3] == 'b' || text[i + 3] == 'A' || text[i + 3] == 'B') &&
        i + 12 > text.size()) {
      end = i;
      break;
    }
    i += need - 1;
  }
  // drop a trailing incomplete UTF-8 sequence
  std::size_t lead = end;
  while (lead > 0 && end - lead < 4 &&
         (static_cast<unsigned char>(text[lead - 1]) & 0xC0) == 0x80) {
    --lead;
  }
  if (lead > 0) {
    const auto b = static_cast<unsigned char>(text[lead - 1]);
    const std::size_t want = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
    if (b >= 0xC0 && end - (lead - 1) < want) end = lead - 1;
  }
  std::string quoted = "\"";
  quoted.append(text.substr(0, end));
  quoted.push_back('"');
  const auto value = TryParse(quoted);
  if (!value || !value->is_string()) return std::nullopt;
  return value->str();
}

ext::ScannedToolArgument Argument(std::string name, const json::Value& value,
                                  std::string_view raw) {
  if (value.is_string()) return {std::move(name), value.str(), true};
  return {std::move(name), std::string(raw), false};
}

// Reads the members of the object at `at` that have closed, for a call whose
// arguments are still being written. False: already malformed.
bool PartialArguments(std::string_view text, std::size_t at,
                      ext::ScannedToolCall* call) {
  at = SkipSpace(text, at);
  if (at >= text.size()) return true;
  if (text[at] != '{') return false;
  at = SkipSpace(text, at + 1);
  while (at < text.size()) {
    if (text[at] == '}') return true;  // closed objects are the caller's
    if (text[at] != '"') return false;
    const std::size_t key_end = StringEnd(text, at);
    if (key_end == kNpos) return true;
    const auto key = TryParse(text.substr(at, key_end - at));
    if (!key || !key->is_string()) return false;
    at = SkipSpace(text, key_end);
    if (at >= text.size()) return true;
    if (text[at] != ':') return false;
    at = SkipSpace(text, at + 1);
    if (at >= text.size()) return true;
    std::size_t end = 0;
    const Scan scan = ValueEnd(text, at, /*final=*/false, &end);
    if (scan == Scan::kBad) return false;
    if (scan == Scan::kOpen) {
      if (text[at] == '"') {
        auto prefix = OpenStringPrefix(text.substr(at + 1));
        if (!prefix) return false;
        call->unfinished =
            ext::ScannedToolArgument{key->str(), std::move(*prefix), true};
      }
      return true;
    }
    const std::string_view raw = text.substr(at, end - at);
    const auto value = TryParse(raw);
    if (!value) return false;
    at = SkipSpace(text, end);
    // A bare scalar is only known to be whole once its delimiter is seen.
    if (at >= text.size()) {
      if (text[end - 1] == '"' || text[end - 1] == '}' || text[end - 1] == ']')
        call->arguments.push_back(Argument(key->str(), *value, raw));
      return true;
    }
    if (text[at] != ',' && text[at] != '}') return false;
    call->arguments.push_back(Argument(key->str(), *value, raw));
    if (text[at] == '}') return true;
    at = SkipSpace(text, at + 1);
  }
  return true;
}

// Position and length of the earliest marker at or after `from`.
std::pair<std::size_t, std::size_t> FindMarker(
    std::string_view text, std::span<const std::string_view> markers,
    std::size_t from) {
  std::pair<std::size_t, std::size_t> best{kNpos, 0};
  for (const auto marker : markers) {
    const std::size_t at = text.find(marker, from);
    if (at < best.first || (at == best.first && marker.size() > best.second)) {
      best = {at, marker.size()};
    }
  }
  return best;
}

// Length of the longest suffix of `text` that is a proper prefix of `marker`.
std::size_t HeldBack(std::string_view text, std::string_view marker) {
  const std::size_t most = std::min(text.size(), marker.size() - 1);
  for (std::size_t n = most; n > 0; --n) {
    if (text.substr(text.size() - n) == marker.substr(0, n)) return n;
  }
  return 0;
}

enum class CallState {
  kComplete,   // name, [ARGS] and a closed JSON value
  kOpen,       // partial text: later text could still complete it
  kTruncated,  // final text ended inside it
  kBad,        // cannot become a call
};

struct RawCall {
  std::size_t begin{0}, end{0};  // of the whole call in the scanned text
  std::size_t arguments_at{0};   // where the argument text starts
  std::string_view name, arguments;
  CallState state{CallState::kBad};
  bool has_arguments{false};  // [ARGS] was written
  bool valid{false};          // complete, named, and the value is an object
};

// One pass over the calls; shared by the dialect scanner and ParseOutput.
std::vector<RawCall> ScanRaw(std::string_view text,
                             std::span<const std::string_view> markers,
                             bool partial) {
  std::vector<RawCall> out;
  auto [at, length] = FindMarker(text, markers, 0);
  while (at != kNpos) {
    RawCall call;
    call.begin = at;
    const std::size_t name_at = at + length;
    // A name holds no marker; a JSON value may (inside a string).
    auto next = FindMarker(text, markers, name_at);
    const std::size_t name_limit = std::min(next.first, text.size());
    const std::size_t args_marker =
        text.substr(0, name_limit).find(kToolArgs, name_at);
    const auto unfinished = [&](bool is_last) {
      return !is_last ? CallState::kBad
             : partial ? CallState::kOpen
                       : CallState::kTruncated;
    };
    if (args_marker == kNpos) {
      call.name = text.substr(name_at, name_limit - name_at);
      call.end = call.arguments_at = name_limit;
      call.state = unfinished(next.first == kNpos);
    } else {
      call.has_arguments = true;
      call.name = text.substr(name_at, args_marker - name_at);
      const std::size_t value_at =
          SkipSpace(text, args_marker + kToolArgs.size());
      call.arguments_at = value_at;
      std::size_t value_end = 0;
      Scan scan = ValueEnd(text, value_at, /*final=*/!partial, &value_end);
      if (scan == Scan::kDone && text[value_at] != '{' &&
          text[value_at] != '[' && text[value_at] != '"' &&
          !TryParse(text.substr(value_at, value_end - value_at))) {
        scan = Scan::kBad;  // a bare word, not a JSON scalar
      }
      if (scan == Scan::kDone) {
        call.arguments = text.substr(value_at, value_end - value_at);
        call.end = value_end;
        call.state = CallState::kComplete;
        const auto value = TryParse(call.arguments);
        call.valid = value && value->is_object() && !call.name.empty();
        next = FindMarker(text, markers, value_end);
      } else if (scan == Scan::kOpen || value_at == text.size()) {
        // The value runs to the end of the text, whatever it holds.
        call.arguments = text.substr(value_at);
        call.end = text.size();
        call.state = unfinished(true);
        next = {kNpos, 0};
      } else {
        next = FindMarker(text, markers, value_at);
        call.end = std::min(next.first, text.size());
        call.arguments = text.substr(value_at, call.end - value_at);
        call.state = CallState::kBad;
      }
    }
    out.push_back(call);
    at = next.first;
    length = next.second;
  }
  return out;
}

}  // namespace

ext::ReasoningTags ReasoningTags(std::string_view open,
                                 std::string_view close) {
  return {open, close, {close}};
}

ext::ReasoningMarkup ReasoningDelimiters(std::string_view open,
                                         std::string_view close) {
  return {std::string(open), std::string(close), /*repeats=*/true};
}

void ScanToolCalls(std::string_view text,
                   std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial) {
  for (const RawCall& raw : ScanRaw(text, markers, partial)) {
    if (raw.state == CallState::kBad || !raw.has_arguments) continue;
    ext::ScannedToolCall call;
    call.name = std::string(raw.name);
    if (raw.state == CallState::kComplete) {
      call.complete = true;
      call.valid = raw.valid;
      // Members with their own text, so non-string values keep the model's
      // spelling.
      if (raw.valid && !PartialArguments(raw.arguments, 0, &call)) {
        call.valid = false;
        call.arguments.clear();
      }
      call.unfinished.reset();
      calls->push_back(std::move(call));
      if (spans) spans->emplace_back(raw.begin, raw.end);
    } else if (PartialArguments(raw.arguments, 0, &call)) {
      // kOpen: the one call later text could still complete. kTruncated: the
      // final text ended inside it; the host does not accept it.
      calls->push_back(std::move(call));
    }
  }
}

sampling::JsonConstraint::ToolSyntax ToolSyntax(std::string_view open) {
  sampling::JsonConstraint::ToolSyntax syntax;
  syntax.open = std::string(open);
  syntax.name_suffix = std::string(kToolArgs);
  syntax.name_delimiters = "[";
  // The model ends a call with its JSON object, but the host's call grammar
  // needs a closing literal: one newline, which costs the model one token.
  syntax.close = std::string(kToolCallClose);
  return syntax;
}

ext::ToolDialect MakeToolDialect(std::string_view open) {
  ext::ToolDialect dialect;
  dialect.markers = {open};
  dialect.closers = {kToolCallClose};
  dialect.scan_tool_calls = &ScanToolCalls;
  dialect.id = std::string(kToolDialectId);
  dialect.syntax = ToolSyntax(open);
  return dialect;
}

ParsedOutput ParseOutput(std::string_view text, bool partial) {
  ParsedOutput out;
  const std::string_view markers[] = {kToolCallsOpen};
  const std::size_t calls_at = text.find(kToolCallsOpen);
  const std::string_view body = text.substr(0, calls_at);
  // The body can still grow only while no call has started.
  const bool growing = partial && calls_at == kNpos;
  const auto held = [&](std::string_view rest, std::string_view closer) {
    return growing ? std::max(HeldBack(rest, closer),
                              HeldBack(rest, kToolCallsOpen))
                   : std::size_t{0};
  };

  // Whitespace before a reasoning block that opens the output is dropped.
  std::size_t at = 0;
  const std::size_t start = SkipSpace(body, 0);
  const std::string_view lead = body.substr(start);
  if (lead.substr(0, kThinkOpen.size()) == kThinkOpen) {
    at = start;
  } else if (growing && lead.size() < kThinkOpen.size() &&
             kThinkOpen.substr(0, lead.size()) == lead) {
    return out;  // nothing but what may still become the opening [THINK]
  }
  while (at < body.size()) {
    const std::size_t open = body.find(kThinkOpen, at);
    if (open == kNpos) {
      std::string_view rest = body.substr(at);
      rest.remove_suffix(held(rest, kThinkOpen));
      out.content.append(rest);
      break;
    }
    out.content.append(body.substr(at, open - at));
    const std::size_t inner = open + kThinkOpen.size();
    const std::size_t close = body.find(kThinkClose, inner);
    if (close == kNpos) {
      std::string_view rest = body.substr(inner);
      rest.remove_suffix(held(rest, kThinkClose));
      out.reasoning.append(rest);
      // [TOOL_CALLS] also ends reasoning.
      out.reasoning_open = calls_at == kNpos;
      break;
    }
    out.reasoning.append(body.substr(inner, close - inner));
    at = close + kThinkClose.size();
  }
  if (calls_at == kNpos) return out;

  const std::string_view tail = text.substr(calls_at);
  std::size_t covered = 0;
  // Text between and after calls is content, unless it is only whitespace.
  const auto append_gap = [&](std::string_view gap) {
    if (SkipSpace(gap, 0) != gap.size()) out.content.append(gap);
  };
  for (const RawCall& raw : ScanRaw(tail, markers, partial)) {
    const bool listed =
        raw.state == CallState::kComplete ||
        (raw.has_arguments && raw.state != CallState::kBad);
    const bool pending = raw.state == CallState::kOpen;
    if (!listed && !pending) continue;  // stays in the text: content
    append_gap(tail.substr(covered, raw.begin - covered));
    covered = pending || raw.state == CallState::kTruncated ? tail.size()
                                                           : raw.end;
    if (!listed) continue;
    OutputToolCall call;
    call.name = std::string(raw.name);
    call.arguments = std::string(raw.arguments);
    call.complete = raw.state == CallState::kComplete;
    call.valid = raw.valid;
    out.tool_calls.push_back(std::move(call));
  }
  std::string_view rest = tail.substr(covered);
  if (partial) rest.remove_suffix(HeldBack(rest, kToolCallsOpen));
  append_gap(rest);
  return out;
}

}  // namespace gufo::models::mistral5_nano::text
