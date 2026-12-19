// Chat template and output parser check for the Mistral 5 Nano extension.
//
//   mistral5_nano_chat_check [MODEL.gguf CONVERSATIONS.json REFERENCE.tsv]
//
// Always runs the JSON spelling, effort mapping, output parser (fixed cases
// and a fuzz over well-formed and random outputs, every prefix of each) and
// tool dialect cases. With a model, the conversations of
// tools/chat/make_conversations.py and the reference of
// tools/chat/llama_chat_ref it also renders every conversation and compares
// the token ids with llama.cpp's. Only the tokenizer metadata of the model is
// read. CPU only.
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat_output.hpp"
#include "chat_template.hpp"
#include "tokenizer.hpp"

namespace {

namespace text = gufo::models::mistral5_nano::text;
namespace ext = gufo::ext;
namespace json = gufo::json;

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    if (failures < 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

void ExpectEq(const std::string& got, const std::string& want,
              const std::string& what) {
  Expect(got == want, what + ": got <" + got + "> want <" + want + ">");
}

bool StartsWith(const std::string& whole, const std::string& prefix) {
  return whole.compare(0, prefix.size(), prefix) == 0;
}

void JsonCases() {
  const auto same = [](const char* in, const char* want) {
    ExpectEq(text::TemplateJson(in), want, std::string("json ") + in);
  };
  same("{}", "{}");
  same("[]", "[]");
  same("{\"a\":1,\"b\":[1,2,{\"c\":null}],\"d\":true}",
       "{\"a\": 1, \"b\": [1, 2, {\"c\": null}], \"d\": true}");
  same("{ \"z\" : 1 , \"a\" : 2 }", "{\"z\": 1, \"a\": 2}");
  same("1.0", "1.0");
  same("1.50", "1.5");
  same("1e3", "1000.0");
  same("1e16", "1e+16");
  same("1e15", "1000000000000000.0");
  same("0.0001", "0.0001");
  same("0.00001", "1e-05");
  same("1.5e-7", "1.5e-07");
  same("1e100", "1e+100");
  same("-0.0", "-0.0");
  same("0.1", "0.1");
  same("123456.789", "123456.789");
  same("-7", "-7");
  same("-0", "0");
  same("9223372036854775807", "9223372036854775807");
  same("-9223372036854775808", "-9223372036854775808");
  same("18446744073709551615", "18446744073709551615");
  same("18446744073709551616", "1.8446744073709552e+19");
  same("\"a\\u00e9\\n\\t\\u0001\\u007f\\\"\\\\/\"",
       "\"a\xC3\xA9\\n\\t\\u0001\x7F\\\"\\\\/\"");
  ExpectEq(text::TemplateJsonString("x\"\b\f\r"), "\"x\\\"\\b\\f\\r\"",
           "json string");
  bool threw = false;
  try {
    (void)text::TemplateJson("{\"a\":");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "malformed JSON throws invalid_argument");
}

void EffortCases() {
  using gufo::ReasoningEffort;
  gufo::ReasoningOptions r;
  ExpectEq(std::string(text::ReasoningEffortName(r)), "high", "default effort");
  r.enabled = false;
  ExpectEq(std::string(text::ReasoningEffortName(r)), "low", "disabled");
  const std::pair<ReasoningEffort, const char*> map[] = {
      {ReasoningEffort::kMinimal, "low"}, {ReasoningEffort::kLow, "low"},
      {ReasoningEffort::kMedium, "high"}, {ReasoningEffort::kHigh, "high"},
      {ReasoningEffort::kXHigh, "max"},   {ReasoningEffort::kMax, "max"}};
  for (const auto& [effort, name] : map) {
    r.effort = effort;
    ExpectEq(std::string(text::ReasoningEffortName(r)), name, "effort map");
  }
}

std::string Show(const text::ParsedOutput& out) {
  std::string s = "R<" + out.reasoning + ">" + (out.reasoning_open ? "+" : "") +
                  " C<" + out.content + ">";
  for (const auto& call : out.tool_calls) {
    s += " T<" + call.name + "|" + call.arguments + "|" +
         (call.complete ? "c" : "-") + (call.valid ? "v" : "-") + ">";
  }
  return s;
}

void ParserCases() {
  const auto final_is = [](const char* in, const char* want) {
    ExpectEq(Show(text::ParseOutput(in, false)), want,
             std::string("final ") + in);
  };
  const auto partial_is = [](const char* in, const char* want) {
    ExpectEq(Show(text::ParseOutput(in, true)), want,
             std::string("partial ") + in);
  };
  final_is("", "R<> C<>");
  final_is("Hello", "R<> C<Hello>");
  final_is("[THINK]plan[/THINK]Hello", "R<plan> C<Hello>");
  final_is(" \n[THINK]plan[/THINK]\nHello", "R<plan> C<\nHello>");
  final_is("[THINK]never closed", "R<never closed>+ C<>");
  final_is("a[THINK]b[/THINK]c[THINK]d[/THINK]e", "R<bd> C<ace>");
  final_is("  leading space kept", "R<> C<  leading space kept>");
  final_is("[/THINK]stray close", "R<> C<[/THINK]stray close>");
  final_is("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Boston\"}",
           "R<> C<> T<get_weather|{\"city\": \"Boston\"}|cv>");
  final_is("[THINK]need it[TOOL_CALLS]f[ARGS]{}", "R<need it> C<> T<f|{}|cv>");
  final_is("[THINK]t[/THINK]Checking.[TOOL_CALLS]a[ARGS]{\"x\": 1}"
           "[TOOL_CALLS]b[ARGS]{\"y\": [1, {\"z\": \"]}[TOOL_CALLS]\"}]}",
           "R<t> C<Checking.> T<a|{\"x\": 1}|cv>"
           " T<b|{\"y\": [1, {\"z\": \"]}[TOOL_CALLS]\"}]}|cv>");
  final_is("[TOOL_CALLS]a[ARGS]{\"x\": 1}\n[TOOL_CALLS]b[ARGS] {}\n",
           "R<> C<> T<a|{\"x\": 1}|cv> T<b|{}|cv>");
  final_is("[TOOL_CALLS]a[ARGS]{\"x\": 1} and then text",
           "R<> C< and then text> T<a|{\"x\": 1}|cv>");
  final_is("[TOOL_CALLS]a[ARGS]{\"x\": ", "R<> C<> T<a|{\"x\": |-->");
  final_is("[TOOL_CALLS]a[ARGS]", "R<> C<> T<a||-->");
  final_is("[TOOL_CALLS]no args marker", "R<> C<[TOOL_CALLS]no args marker>");
  final_is("[TOOL_CALLS]a[ARGS]not json", "R<> C<[TOOL_CALLS]a[ARGS]not json>");
  final_is("[TOOL_CALLS]a[ARGS][1, 2]", "R<> C<> T<a|[1, 2]|c->");
  final_is("[TOOL_CALLS]a[ARGS]{\"x\": }", "R<> C<> T<a|{\"x\": }|c->");
  final_is("[TOOL_CALLS][ARGS]{}", "R<> C<> T<|{}|c->");
  final_is("[TOOL_CALLS]a[TOOL_CALLS]b[ARGS]{}",
           "R<> C<[TOOL_CALLS]a> T<b|{}|cv>");
  final_is("x [TOOL_CALLS]a[ARGS]{\"s\": \"\\\"}\"}", "R<> C<x > T<a|{\"s\": \"\\\"}\"}|cv>");

  partial_is("", "R<> C<>");
  partial_is(" ", "R<> C<>");
  partial_is("[THI", "R<> C<>");
  partial_is("[THIS", "R<> C<[THIS>");
  partial_is("[THINK]abc[/TH", "R<abc>+ C<>");
  partial_is("[THINK]abc[", "R<abc>+ C<>");
  partial_is("[THINK]abc[x", "R<abc[x>+ C<>");
  partial_is("Hello [TOOL_", "R<> C<Hello >");
  partial_is("Hello [TOOL_CALLS]get_w", "R<> C<Hello >");
  partial_is("Hello [TOOL_CALLS]f[ARGS]", "R<> C<Hello > T<f||-->");
  partial_is("Hello [TOOL_CALLS]f[ARGS]{\"a\": \"b", "R<> C<Hello > T<f|{\"a\": \"b|-->");
  partial_is("[TOOL_CALLS]f[ARGS]{}[TOOL", "R<> C<> T<f|{}|cv>");
  partial_is("[TOOL_CALLS]f[ARGS]{} tail [TOOL", "R<> C< tail > T<f|{}|cv>");
}

std::string ShowScan(const std::vector<ext::ScannedToolCall>& calls,
                     const std::vector<std::pair<std::size_t, std::size_t>>& spans) {
  std::string s;
  for (const auto& call : calls) {
    s += "T<" + call.name;
    for (const auto& a : call.arguments) {
      s += "|" + a.name + (a.is_string ? "=s:" : "=j:") + a.value;
    }
    if (call.unfinished) s += "|~" + call.unfinished->name + "=" + call.unfinished->value;
    s += std::string("|") + (call.complete ? "c" : "-") + (call.valid ? "v" : "-") + ">";
  }
  for (const auto& [b, e] : spans) {
    s += " [" + std::to_string(b) + "," + std::to_string(e) + ")";
  }
  return s;
}

void DialectCases() {
  const std::string_view markers[] = {text::kToolCallsOpen};
  const auto scan_is = [&](const char* in, bool partial, const char* want) {
    std::vector<ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    text::ScanToolCalls(in, markers, &calls, &spans, partial);
    ExpectEq(ShowScan(calls, spans), want,
             std::string(partial ? "scan partial " : "scan ") + in);
  };
  scan_is("[TOOL_CALLS]f[ARGS]{\"city\": \"Bo\\u00e9\\n\", \"n\": 1.50, \"o\": {\"a\": [1]}, \"b\": true}",
          false, "T<f|city=s:Bo\xC3\xA9\n|n=j:1.50|o=j:{\"a\": [1]}|b=j:true|cv> [0,80)");
  scan_is("[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{\"a\": \"x\"} trailing", false,
          "T<f|cv>T<g|a=s:x|cv> [0,21) [21,50)");
  scan_is("[TOOL_CALLS]f[ARGS][1]", false, "T<f|c-> [0,22)");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 1, \"b\": \"par", true, "T<f|a=j:1|~b=par|-->");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 1, \"b\": \"par\\", true, "T<f|a=j:1|~b=par|-->");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 1, \"b\": \"p\xC3", true, "T<f|a=j:1|~b=p|-->");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 12", true, "T<f|-->");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 12,", true, "T<f|a=j:12|-->");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": [1, 2", true, "T<f|-->");
  scan_is("[TOOL_CALLS]f[AR", true, "");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\" 1", true, "");
  scan_is("[TOOL_CALLS]f[ARGS]{\"a\": 1", false, "T<f|-->");

  // The host refuses the model's own marker and takes one with '<'.
  bool refused = false;
  try {
    ext::RegisterToolDialect(text::MakeToolDialect(text::kToolCallsOpen));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "host refuses a marker without '<'");
  static constexpr std::string_view kStreamed = "<[TOOL_CALLS]>";
  bool accepted = true;
  try {
    ext::RegisterToolDialect(text::MakeToolDialect(kStreamed));
  } catch (const std::exception& e) {
    accepted = false;
    std::fprintf(stderr, "register: %s\n", e.what());
  }
  Expect(accepted && ext::FindToolDialect(text::kToolDialectId) != nullptr,
         "host takes the dialect with a '<' marker");
  // The host compiles an argument grammar from the syntax description.
  bool compiled = true;
  try {
    const auto grammar = gufo::sampling::JsonConstraint::ToolParameters(
        json::parse("{\"type\": \"object\", \"properties\": {\"city\": "
                    "{\"type\": \"string\"}}, \"required\": [\"city\"], \"additionalProperties\": false}"),
        /*strict=*/true, text::ToolSyntax(kStreamed));
    compiled = grammar != nullptr;
  } catch (const std::exception& e) {
    compiled = false;
    std::fprintf(stderr, "grammar: %s\n", e.what());
  }
  Expect(compiled, "host compiles a tool argument grammar for the syntax");
  const std::string_view streamed[] = {kStreamed};
  std::vector<ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  text::ScanToolCalls("<[TOOL_CALLS]>f[ARGS]{\"a\": 1}", streamed, &calls,
                      &spans, false);
  ExpectEq(ShowScan(calls, spans), "T<f|a=j:1|cv> [0,29)", "streamed marker");
}

// ---- fuzz ----

struct Rng {
  std::mt19937_64 gen{12345};
  std::size_t operator()(std::size_t n) { return gen() % n; }
};

const char* const kWords[] = {"alpha", " ", "\n", "[", "]", "[THI", "[/TH",
                              "[TOOL", "[ARG", "é", "日本", "🎉", "{", "}",
                              "\"", "\\", "x=1", ", ", ": ", "The answer"};
constexpr std::size_t kWordCount = sizeof(kWords) / sizeof(kWords[0]);

std::string Words(Rng& rng, std::size_t most) {
  std::string s;
  for (std::size_t n = rng(most + 1); n > 0; --n) s += kWords[rng(kWordCount)];
  return s;
}

bool HasMarker(const std::string& s) {
  for (const auto m : {text::kThinkOpen, text::kThinkClose,
                       text::kToolCallsOpen, text::kToolArgs}) {
    if (s.find(m) != std::string::npos) return true;
  }
  return false;
}

std::string CleanWords(Rng& rng, std::size_t most) {
  std::string s;
  do {
    s = Words(rng, most);
  } while (HasMarker(s));
  return s;
}

// NOLINTNEXTLINE(misc-no-recursion)
std::string RandomJson(Rng& rng, int depth) {
  switch (rng(depth < 3 ? 8 : 5)) {
    case 0: return std::to_string(static_cast<long>(rng(2000)) - 1000);
    case 1: return rng(2) ? "1.5e-7" : "0.25";
    case 2: return rng(3) == 0 ? "null" : rng(2) ? "true" : "false";
    case 3:
    case 4: return text::TemplateJsonString(Words(rng, 4));
    case 5:
    case 6: {
      std::string s = "{";
      for (std::size_t i = 0, n = rng(4); i < n; ++i) {
        if (i) s += ", ";
        s += text::TemplateJsonString("k" + std::to_string(i) + Words(rng, 1)) +
             ": " + RandomJson(rng, depth + 1);
      }
      return s + "}";
    }
    default: {
      std::string s = "[";
      for (std::size_t i = 0, n = rng(4); i < n; ++i) {
        if (i) s += ", ";
        s += RandomJson(rng, depth + 1);
      }
      return s + "]";
    }
  }
}

std::string RandomObject(Rng& rng) {
  std::string s = "{";
  for (std::size_t i = 0, n = rng(4); i < n; ++i) {
    if (i) s += ", ";
    s += text::TemplateJsonString("a" + std::to_string(i) + Words(rng, 1)) +
         ": " + RandomJson(rng, 0);
  }
  return s + "}";
}

std::size_t prefixes_checked = 0;

void WellFormedFuzz(std::size_t rounds) {
  Rng rng;
  const std::string_view markers[] = {text::kToolCallsOpen};
  for (std::size_t round = 0; round < rounds; ++round) {
    std::string reasoning, content;
    std::vector<std::pair<std::string, std::string>> calls;
    std::string out;
    const bool think = rng(2) == 0;
    if (think) {
      reasoning = CleanWords(rng, 8);
      out += "[THINK]" + reasoning;
    }
    const std::size_t n_calls = rng(3) == 0 ? 0 : rng(4);
    const bool closed = think && (n_calls == 0 || rng(4) != 0);
    if (closed) out += "[/THINK]";
    if (!think || closed) {
      content = CleanWords(rng, 8);
      // leading whitespace before [THINK] is dropped, and whitespace that
      // could precede an opening [THINK] is undecidable: avoid both
      while (!think && !content.empty() &&
             (content[0] == ' ' || content[0] == '\n')) {
        content.erase(0, 1);
      }
      out += content;
    }
    for (std::size_t i = 0; i < n_calls; ++i) {
      std::string name = "fn" + std::to_string(rng(50));
      std::string args = RandomObject(rng);
      out += "[TOOL_CALLS]" + name + "[ARGS]" + args;
      calls.emplace_back(std::move(name), std::move(args));
    }
    const auto final_out = text::ParseOutput(out, false);
    const std::string where = " in <" + out + ">";
    ExpectEq(final_out.reasoning, reasoning, "fuzz reasoning" + where);
    ExpectEq(final_out.content, content, "fuzz content" + where);
    Expect(final_out.tool_calls.size() == calls.size(), "fuzz calls" + where);
    for (std::size_t i = 0;
         i < calls.size() && i < final_out.tool_calls.size(); ++i) {
      const auto& call = final_out.tool_calls[i];
      Expect(call.name == calls[i].first && call.arguments == calls[i].second &&
                 call.complete && call.valid,
             "fuzz call " + std::to_string(i) + where);
    }
    // the dialect scanner agrees, and its arguments rebuild the object
    if (!calls.empty()) {
      const std::string tail = out.substr(out.find("[TOOL_CALLS]"));
      std::vector<ext::ScannedToolCall> scanned;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      text::ScanToolCalls(tail, markers, &scanned, &spans, false);
      Expect(scanned.size() == calls.size() && spans.size() == calls.size(),
             "fuzz scan count" + where);
      for (std::size_t i = 0; i < scanned.size() && i < calls.size(); ++i) {
        std::string rebuilt = "{";
        for (std::size_t k = 0; k < scanned[i].arguments.size(); ++k) {
          const auto& a = scanned[i].arguments[k];
          if (k) rebuilt += ", ";
          rebuilt += text::TemplateJsonString(a.name) + ": " +
                     (a.is_string ? text::TemplateJsonString(a.value) : a.value);
        }
        rebuilt += "}";
        Expect(scanned[i].complete && scanned[i].valid &&
                   scanned[i].name == calls[i].first &&
                   rebuilt == calls[i].second,
               "fuzz scan call: got " + rebuilt + " want " + calls[i].second);
      }
    }
    // every prefix: partial results only grow towards the final ones
    text::ParsedOutput before;
    for (std::size_t cut = 0; cut <= out.size(); ++cut) {
      ++prefixes_checked;
      const auto now = text::ParseOutput(std::string_view(out).substr(0, cut), true);
      const std::string at = " at " + std::to_string(cut) + where;
      Expect(StartsWith(final_out.reasoning, now.reasoning), "prefix reasoning" + at);
      Expect(StartsWith(final_out.content, now.content), "prefix content" + at);
      Expect(StartsWith(now.reasoning, before.reasoning) &&
                 StartsWith(now.content, before.content) &&
                 now.tool_calls.size() >= before.tool_calls.size(),
             "prefix grows" + at);
      Expect(now.tool_calls.size() <= calls.size(), "prefix calls" + at);
      for (std::size_t i = 0; i < now.tool_calls.size() && i < calls.size(); ++i) {
        Expect(now.tool_calls[i].name == calls[i].first &&
                   StartsWith(calls[i].second, now.tool_calls[i].arguments),
               "prefix call" + at);
      }
      before = now;
      if (cut >= out.find("[TOOL_CALLS]") && !calls.empty()) {
        const std::string tail = out.substr(out.find("[TOOL_CALLS]"),
                                            cut - out.find("[TOOL_CALLS]"));
        std::vector<ext::ScannedToolCall> scanned;
        std::vector<std::pair<std::size_t, std::size_t>> spans;
        text::ScanToolCalls(tail, markers, &scanned, &spans, true);
        Expect(scanned.size() <= calls.size(), "prefix scan" + at);
      }
    }
  }
}

void RandomFuzz(std::size_t rounds) {
  Rng rng;
  rng.gen.seed(777);
  const char* const pieces[] = {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
                                "{", "}", "\"", "\\", "[", "]", ":", ",", " ",
                                "name", "1", "tru", "null", "é", "\n", "{\"a\": 1}"};
  const std::string_view markers[] = {text::kToolCallsOpen};
  for (std::size_t round = 0; round < rounds; ++round) {
    std::string out;
    for (std::size_t n = rng(24); n > 0; --n) out += pieces[rng(20)];
    for (std::size_t cut = 0; cut <= out.size(); ++cut) {
      ++prefixes_checked;
      const std::string_view head = std::string_view(out).substr(0, cut);
      for (const bool partial : {true, false}) {
        const auto parsed = text::ParseOutput(head, partial);
        // nothing is invented: every piece of output comes from the text
        Expect(parsed.reasoning.size() + parsed.content.size() <= head.size(),
               "random sizes in <" + std::string(head) + ">");
        std::vector<ext::ScannedToolCall> scanned;
        std::vector<std::pair<std::size_t, std::size_t>> spans;
        const std::size_t first = head.find(text::kToolCallsOpen);
        if (first != std::string_view::npos) {
          text::ScanToolCalls(head.substr(first), markers, &scanned, &spans, partial);
          std::size_t last_end = 0;
          for (const auto& [b, e] : spans) {
            Expect(b >= last_end && e > b && e <= head.size() - first,
                   "random spans in <" + std::string(head) + ">");
            last_end = e;
          }
          // the final parse lists the same complete calls
          if (!partial) {
            std::size_t complete = 0;
            for (const auto& c : parsed.tool_calls) complete += c.complete;
            Expect(complete == spans.size(),
                   "random complete calls in <" + std::string(head) + ">");
          }
        }
      }
    }
  }
}

// ---- reference comparison ----

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

ext::ChatRequest RequestOf(const json::Value& conv, text::RenderOptions* options) {
  ext::ChatRequest request;
  const json::Value* messages = conv.find("messages");
  for (const auto& m : messages->items()) {
    ext::ChatMessage message;
    const std::string role = m.member_str("role");
    message.role = role == "system"      ? ext::ChatRole::kSystem
                   : role == "user"      ? ext::ChatRole::kUser
                   : role == "assistant" ? ext::ChatRole::kAssistant
                                         : ext::ChatRole::kTool;
    message.content = m.member_str("content");
    message.thought = m.member_str("reasoning_content");
    message.tool_call_id = m.member_str("tool_call_id");
    if (const auto* calls = m.find("tool_calls")) {
      for (const auto& c : calls->items()) {
        ext::ChatMessage::ToolCall call;
        call.id = c.member_str("id");
        const json::Value* fn = c.find("function");
        call.name = fn->member_str("name");
        if (const auto* args = fn->find("arguments")) {
          for (const auto& [key, value] : args->members()) {
            call.arguments.push_back(
                {key,
                 value.is_string()
                     ? value.str()
                     : value.dump(json::Value::Numbers::kAsParsed),
                 value.is_string()});
          }
        }
        message.tool_calls.push_back(std::move(call));
      }
    }
    request.messages.push_back(std::move(message));
  }
  if (const auto* tools = conv.find("tools")) {
    for (const auto& t : tools->items()) {
      const json::Value* fn = t.find("function");
      ext::ChatTool tool;
      tool.name = fn->member_str("name");
      tool.description = fn->member_str("description");
      if (const auto* p = fn->find("parameters")) {
        tool.parameters_json = p->dump(json::Value::Numbers::kAsParsed);
      }
      request.tools.push_back(std::move(tool));
    }
  }
  const std::string effort = conv.member_str("reasoning_effort");
  if (effort == "low") request.reasoning.effort = gufo::ReasoningEffort::kLow;
  if (effort == "high") request.reasoning.effort = gufo::ReasoningEffort::kHigh;
  if (effort == "max") request.reasoning.effort = gufo::ReasoningEffort::kMax;
  // the reference template closes a final assistant message
  options->close_final_assistant = true;
  return request;
}

// Behaviour the reference cannot show: Gufo request fields with no
// counterpart in the template's input.
void RequestCases(const text::ChatTemplate& tmpl, const text::Tokenizer& tok) {
  using ext::ChatMessage;
  using ext::ChatRole;
  const auto show = [&](const ext::ChatRequest& request,
                        text::RenderOptions options = {}) {
    const auto ids = tmpl.Render(request, options);
    return tok.Detokenize(ids, true);
  };
  const std::string settings =
      "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
  {
    ext::ChatRequest r({{ChatRole::kUser, "q"}, {ChatRole::kAssistant, "partial ans"}});
    ExpectEq(show(r), "<s>" + settings + "[INST]q[/INST]partial ans",
             "final assistant message stays open");
    ExpectEq(show(r, {.close_final_assistant = true}),
             "<s>" + settings + "[INST]q[/INST]partial ans</s>",
             "final assistant message closed on request");
  }
  {
    ext::ChatRequest r({{ChatRole::kDeveloper, "dev"}, {ChatRole::kSystem, "sys"},
                        {ChatRole::kUser, "q"}});
    ExpectEq(show(r),
             "<s>[SYSTEM_PROMPT]dev[/SYSTEM_PROMPT][SYSTEM_PROMPT]sys"
             "[/SYSTEM_PROMPT]" + settings + "[INST]q[/INST]",
             "developer renders as system");
  }
  {
    ext::ChatRequest r({{ChatRole::kUser, "q"}});
    r.messages[0].framing_suffix = "\n\nAnswer in JSON.";
    ExpectEq(show(r), "<s>" + settings + "[INST]q\n\nAnswer in JSON.[/INST]",
             "framing suffix");
  }
  {
    ext::ChatRequest r({{ChatRole::kUser, "q"}});
    r.messages[0].images.push_back({});
    bool threw = false;
    try {
      (void)tmpl.Render(r);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw, "image input without a grid is rejected");
  }
  {
    // Images in place: per image row its [IMG] tokens, [IMG_BREAK] between
    // rows, [IMG_END] after the last; no separator around an image.
    ext::ChatRequest r({{ChatRole::kUser, "onetwo"}});
    r.messages[0].images.push_back({.offset = 3});
    r.messages[0].images.push_back({.offset = 6});
    const std::vector<text::ImageGrid> grids = {{2, 2}, {1, 1}};
    std::vector<std::size_t> first;
    text::RenderOptions options;
    options.images = &grids;
    options.image_first = &first;
    ExpectEq(show(r, options),
             "<s>" + settings + "[INST]one[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]"
             "two[IMG][IMG_END][/INST]",
             "image grids");
    const auto ids = tmpl.Render(r, options);
    Expect(first.size() == 4 && first[2] < ids.size() &&
               ids[first[2]] == tok.Find("[IMG]") &&
               ids[first[3]] == tok.Find("[IMG]") && first[3] > first[2] + 5,
           "image positions");
    const std::vector<text::ImageGrid> one = {{2, 2}};
    options.images = &one;
    bool threw = false;
    try {
      (void)tmpl.Render(r, options);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw, "image without a grid is rejected");
  }
  {
    ext::ChatRequest r({{ChatRole::kUser, "q1"},
                        {ChatRole::kAssistant, "a1", "", "t1"},
                        {ChatRole::kUser, "q2"},
                        {ChatRole::kAssistant, "a2", "", "t2"}});
    ExpectEq(show(r),
             "<s>" + settings + "[INST]q1[/INST][THINK]t1[/THINK]a1</s>"
             "[INST]q2[/INST][THINK]t2[/THINK]a2",
             "thoughts kept by default");
    r.reasoning.preserve_thinking = false;
    ExpectEq(show(r),
             "<s>" + settings + "[INST]q1[/INST]a1</s>"
             "[INST]q2[/INST][THINK]t2[/THINK]a2",
             "earlier thoughts dropped without preserve_thinking");
  }
  {
    ChatMessage m(ChatRole::kAssistant, "onetwothree", "", "T1T2");
    m.parts = {{false, 3}, {true, 2}, {false, 6}, {false, 11}, {true, 4}};
    ext::ChatRequest r({{ChatRole::kUser, "q"}, m, {ChatRole::kUser, "next"}});
    ExpectEq(show(r),
             "<s>" + settings + "[INST]q[/INST]one[THINK]T1[/THINK]twothree"
             "[THINK]T2[/THINK]</s>[INST]next[/INST]",
             "parts in the client's order");
  }
  {
    ChatMessage m(ChatRole::kAssistant, "");
    ChatMessage::ToolCall call;
    call.id = "c1";
    call.name = "f";
    call.partial_arguments = "{\"a\":  1";
    m.tool_calls.push_back(call);
    ext::ChatRequest r({{ChatRole::kUser, "q"}, m});
    ExpectEq(show(r), "<s>" + settings + "[INST]q[/INST][TOOL_CALLS]f[ARGS]{\"a\":  1",
             "partial arguments are written as they are");
  }
  {
    // The serving runner's history: one newline after each call, as the call
    // grammar makes the model write them; none after an open final call.
    ChatMessage m(ChatRole::kAssistant, "");
    for (const char* name : {"f", "g"}) {
      ChatMessage::ToolCall call;
      call.id = name;
      call.name = name;
      call.partial_arguments = "{\"a\": 1}";
      m.tool_calls.push_back(call);
    }
    ext::ChatRequest r({{ChatRole::kUser, "q"}, m, {ChatRole::kUser, "next"}});
    const std::string head = "<s>" + settings + "[INST]q[/INST]";
    ExpectEq(show(r),
             head + "[TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]g[ARGS]{\"a\": 1}</s>"
                    "[INST]next[/INST]",
             "calls as the template writes them");
    ExpectEq(show(r, {.call_close = true}),
             head + "[TOOL_CALLS]f[ARGS]{\"a\": 1}\n[TOOL_CALLS]g[ARGS]{\"a\": 1}\n</s>"
                    "[INST]next[/INST]",
             "calls closed as the runner generates them");
    ext::ChatRequest open({{ChatRole::kUser, "q"}, m});
    ExpectEq(show(open, {.call_close = true}),
             head + "[TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]g[ARGS]{\"a\": 1}",
             "an open final message keeps its calls open");
  }
  {
    // tool_choice none: the tools are left out of the prompt.
    ext::ChatRequest r({{ChatRole::kUser, "q"}});
    ext::ChatTool tool;
    tool.name = "f";
    tool.description = "d";
    r.tools.push_back(tool);
    const std::string with = show(r);
    r.tool_choice = ext::ChatRequest::ToolChoice::kNone;
    Expect(with.find("[AVAILABLE_TOOLS]") != std::string::npos,
           "tools are listed by default");
    ExpectEq(show(r), "<s>" + settings + "[INST]q[/INST]",
             "tool_choice none leaves the tools out");
  }
  {
    ext::ChatRequest r({{ChatRole::kUser, "q"}});
    r.tools.push_back({"f", "d", "not json", ""});
    bool threw = false;
    try {
      (void)tmpl.Render(r);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw, "malformed tool parameters are rejected");
  }
}

int CompareWithReference(const std::string& model, const std::string& convs_path,
                         const std::string& ref_path) {
  std::string error;
  gufo::core::GgufOpenOptions open_options;
  open_options.allow_unsized_tensors = true;
  const auto reader =
      gufo::core::GgufReader::OpenFile(model, &error, open_options);
  if (!reader) {
    std::fprintf(stderr, "open %s: %s\n", model.c_str(), error.c_str());
    return 1;
  }
  auto tokenizer = text::Tokenizer::Load(*reader, &error);
  if (!tokenizer) {
    std::fprintf(stderr, "tokenizer: %s\n", error.c_str());
    return 1;
  }
  const auto tmpl = text::ChatTemplate::Create(*tokenizer, &error);
  if (!tmpl) {
    std::fprintf(stderr, "template: %s\n", error.c_str());
    return 1;
  }
  const int before = failures;
  RequestCases(*tmpl, *tokenizer);
  std::printf("request cases: %d failures\n", failures - before);
  const json::Value convs = json::parse(ReadFile(convs_path));
  std::ifstream ref(ref_path);
  std::string line;
  std::size_t index = 0, same = 0, differ = 0, expected_same = 0,
              expected_differ = 0, tokens = 0, ref_errors = 0;
  for (const auto& conv : convs.items()) {
    if (!std::getline(ref, line)) {
      std::fprintf(stderr, "reference ends at %zu\n", index);
      return 1;
    }
    const std::string want = line.substr(line.find('\t') + 1);
    text::RenderOptions options;
    std::string got;
    try {
      const auto ids = tmpl->Render(RequestOf(conv, &options), options);
      tokens += ids.size();
      for (std::size_t i = 0; i < ids.size(); ++i) {
        got += (i ? " " : "") + std::to_string(ids[i]);
      }
    } catch (const std::exception& e) {
      got = std::string("THROWS ") + e.what();
    }
    const bool expect_difference =
        conv.find("expect_difference") != nullptr;
    if (want.rfind("ERROR", 0) == 0) ++ref_errors;
    if (expect_difference) {
      (got == want ? expected_same : expected_differ)++;
    } else if (got == want) {
      ++same;
    } else {
      ++differ;
      if (differ <= 5) {
        // the first id that differs, with the text around it
        const auto ids_of = [](const std::string& line) {
          std::vector<std::int32_t> ids;
          std::istringstream in(line);
          for (std::string item; in >> item;) {
            try {
              ids.push_back(std::stoi(item));
            } catch (const std::exception&) {
              break;
            }
          }
          return ids;
        };
        const auto a = ids_of(got), b = ids_of(want);
        std::size_t at = 0;
        while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
        const auto around = [&](const std::vector<std::int32_t>& ids) {
          const std::size_t from = at < 12 ? 0 : at - 12;
          const std::size_t to = std::min(ids.size(), at + 12);
          return tokenizer->Detokenize(
              std::span<const std::int32_t>(ids).subspan(from, to - from), true);
        };
        std::fprintf(stderr,
                     "MISMATCH conversation %zu at token %zu (%zu vs %zu ids)\n"
                     "  got  ...%s\n  want ...%s\n",
                     index, at, a.size(), b.size(), around(a).c_str(),
                     around(b).c_str());
        if (b.empty()) std::fprintf(stderr, "  reference: %s\n", want.c_str());
        if (a.empty()) std::fprintf(stderr, "  rendered: %s\n", got.c_str());
      }
    }
    ++index;
  }
  std::printf(
      "conversations %zu: ids exact %zu, mismatches %zu; deliberate-difference "
      "cases %zu (differ %zu, same %zu); reference errors %zu; tokens %zu\n",
      index, same, differ, expected_same + expected_differ, expected_differ,
      expected_same, ref_errors, tokens);
  return differ == 0 && expected_same == 0 && failures == before ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  JsonCases();
  EffortCases();
  ParserCases();
  DialectCases();
  WellFormedFuzz(4000);
  RandomFuzz(20000);
  std::printf("fixed and fuzz cases: %d failures (%zu prefixes parsed)\n",
              failures, prefixes_checked);
  int status = failures == 0 ? 0 : 1;
  if (argc >= 4) status |= CompareWithReference(argv[1], argv[2], argv[3]);
  std::printf("%s\n", status == 0 ? "ok" : "FAILED");
  return status;
}
