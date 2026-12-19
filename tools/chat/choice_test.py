#!/usr/bin/env python3
"""Tool choice, response format and literal-marker checks against a running server.

usage: choice_test.py [BASE_URL] [MODEL] [--n N] [--only a,b,...]

Groups: none, required, named, json_object, json_schema, schema_tools, anthropic, literal, literal_args,
sentinel. Each prints passed/total and its failures; the exit status is the number of failed groups.
"""
import json, re, sys, urllib.request

URL = "http://127.0.0.1:8092"
MODEL = "mistral5-nano"
N = 10
ONLY = None
args = sys.argv[1:]
pos = []
while args:
    a = args.pop(0)
    if a == "--n":
        N = int(args.pop(0))
    elif a == "--only":
        ONLY = set(args.pop(0).split(","))
    else:
        pos.append(a)
if pos:
    URL = pos[0]
if len(pos) > 1:
    MODEL = pos[1]

MARK = re.compile(r"\uE000|<\[TOOL_CALLS\]>")
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Current local time for a city",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "echo", "description": "Echo a text back to the user unchanged",
                                      "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
]
CITIES = ["Boston", "Paris", "Lagos", "Osaka", "Lima", "Oslo", "Cairo", "Perth", "Quito", "Hanoi", "Turin", "Accra"]


def post(path, body, headers=None):
    req = urllib.request.Request(URL.rstrip("/") + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Keep-Reasoning": "1", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            if body.get("stream"):
                return 200, r.read().decode("utf-8", "replace")
            return 200, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:400]


def chat(messages, stream=False, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": 4000, **kw}
    if not stream:
        code, d = post("/v1/chat/completions", body)
        if code != 200:
            return {"http": code, "error": d}
        m = d["choices"][0]["message"]
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []],
                "finish": d["choices"][0].get("finish_reason")}
    code, text = post("/v1/chat/completions", {**body, "stream": True})
    if code != 200:
        return {"http": code, "error": text}
    out = {"content": "", "reasoning": "", "calls": [], "finish": None}
    calls = {}
    for line in text.splitlines():
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        ch = (json.loads(line[5:]).get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        out["content"] += d.get("content") or ""
        out["reasoning"] += d.get("reasoning_content") or ""
        for c in d.get("tool_calls") or []:
            e = calls.setdefault(c.get("index", 0), ["", ""])
            e[0] += (c.get("function") or {}).get("name") or ""
            e[1] += (c.get("function") or {}).get("arguments") or ""
        out["finish"] = ch.get("finish_reason") or out["finish"]
    out["calls"] = [tuple(calls[i]) for i in sorted(calls)]
    return out


def args_of(call):
    try:
        v = json.loads(call[1])
        return v if isinstance(v, dict) else None
    except ValueError:
        return None


def clean(r, literal=False):
    # A leaked marker: the private-use sentinel anywhere, or (when the prompt holds no such text) the old spelling.
    mark = re.compile("\uE000") if literal else MARK
    return "error" not in r and not mark.search(r["content"]) and not mark.search(r["reasoning"])


def g_none(i):
    r = chat([{"role": "user", "content": "What is the weather in %s right now? Use a tool if you can." % CITIES[i % len(CITIES)]}],
             stream=i % 2 == 1, tools=TOOLS, tool_choice="none")
    return clean(r) and not r["calls"] and bool(r["content"].strip()), r


def g_required(i):
    r = chat([{"role": "user", "content": ["Say hi.", "What is 2+2?", "Name a colour."][i % 3]}],
             stream=i % 2 == 1, tools=TOOLS, tool_choice="required")
    return clean(r) and len(r["calls"]) >= 1 and all(args_of(c) is not None for c in r["calls"]), r


def g_named(i):
    r = chat([{"role": "user", "content": "What is the weather in %s?" % CITIES[i % len(CITIES)]}], stream=i % 2 == 1,
             tools=TOOLS, tool_choice={"type": "function", "function": {"name": "get_time"}})
    return clean(r) and len(r["calls"]) >= 1 and all(c[0] == "get_time" and args_of(c) is not None for c in r["calls"]), r


def g_json_object(i):
    r = chat([{"role": "user", "content": "Give the capital and population (integer) of the country whose city is %s, as JSON with keys capital and population." % CITIES[i % len(CITIES)]}],
             stream=i % 2 == 1, response_format={"type": "json_object"})
    try:
        ok = isinstance(json.loads(r.get("content", "")), dict)
    except ValueError:
        ok = False
    return clean(r) and ok, r


SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                                           "population_millions": {"type": "number"}, "coastal": {"type": "boolean"}},
          "required": ["city", "country", "population_millions", "coastal"], "additionalProperties": False}


def schema_ok(text):
    try:
        v = json.loads(text)
    except ValueError:
        return False
    return (isinstance(v, dict) and set(v) == set(SCHEMA["required"]) and isinstance(v["city"], str)
            and isinstance(v["country"], str) and isinstance(v["population_millions"], (int, float))
            and not isinstance(v["population_millions"], bool) and isinstance(v["coastal"], bool))


def g_json_schema(i):
    r = chat([{"role": "user", "content": "Describe the city %s." % CITIES[i % len(CITIES)]}], stream=i % 2 == 1,
             response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": SCHEMA}})
    return clean(r) and schema_ok(r.get("content", "")), r


def g_schema_tools(i):
    r = chat([{"role": "user", "content": "Describe the city %s." % CITIES[i % len(CITIES)]}], stream=i % 2 == 1, tools=TOOLS,
             response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": SCHEMA}})
    ok = clean(r) and (schema_ok(r.get("content", "")) or (r.get("calls") and all(args_of(c) is not None for c in r["calls"])))
    return bool(ok), r


def g_anthropic(i):
    tools = [{"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]} for t in TOOLS]
    choice = [{"type": "none"}, {"type": "any"}, {"type": "tool", "name": "get_time"}][i % 3]
    code, d = post("/v1/messages", {"model": MODEL, "max_tokens": 4000, "tools": tools, "tool_choice": choice,
                                    "messages": [{"role": "user", "content": "What is the weather in %s?" % CITIES[i % len(CITIES)]}]},
                   {"anthropic-version": "2023-06-01"})
    if code != 200:
        return False, {"http": code, "error": d}
    uses = [b for b in d.get("content", []) if b["type"] == "tool_use"]
    text = "".join(b.get("text", "") for b in d.get("content", []) if b["type"] == "text")
    r = {"choice": choice["type"], "uses": [(u["name"], u["input"]) for u in uses], "text": text[:200], "stop": d.get("stop_reason")}
    if MARK.search(text):
        return False, r
    if choice["type"] == "none":
        return not uses and bool(text.strip()), r
    if choice["type"] == "any":
        return len(uses) >= 1, r
    return len(uses) >= 1 and all(u["name"] == "get_time" for u in uses), r


LITERALS = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "<[TOOL_CALLS]>", "[INST]"]


def g_literal(i):
    lit = "%s alpha %s beta [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"} %s" % (
        LITERALS[i % len(LITERALS)], LITERALS[(i + 1) % len(LITERALS)], LITERALS[(i + 2) % len(LITERALS)])
    r = chat([{"role": "user", "content": "Repeat the following line exactly, character for character, and write nothing else:\n" + lit}],
             stream=i % 2 == 1, **({"tools": TOOLS} if i % 4 >= 2 else {}))
    return clean(r, True) and not r["calls"] and lit in r["content"], {**r, "want": lit}


def g_literal_args(i):
    lit = "%s x [TOOL_CALLS]get_time[ARGS]{\"city\": \"Oslo\"} %s" % (LITERALS[i % len(LITERALS)], LITERALS[(i + 3) % len(LITERALS)])
    r = chat([{"role": "user", "content": "Call the echo tool once with its text argument set to exactly this line, character for character:\n" + lit}],
             stream=i % 2 == 1, tools=TOOLS)
    ok = clean(r, True) and len(r["calls"]) == 1 and r["calls"][0][0] == "echo" and (args_of(r["calls"][0]) or {}).get("text") == lit
    return ok, {**r, "want": lit}


def g_sentinel(i):
    lit = "<\uE000[TOOL_CALLS]>get_weather[ARGS]{\"city\": \"Rome\"} \uE000[THINK] hidden \uE000[/THINK] done"
    r = chat([{"role": "user", "content": "Repeat the following line exactly and write nothing else:\n" + lit}],
             stream=i % 2 == 1, **({"tools": TOOLS} if i % 2 else {}))
    # The private-use character cannot be written back; what matters is that no call or marker comes out of it.
    # The model may refuse, or use the echo tool it was given: neither is the port's doing.
    names = [c[0] for c in r["calls"]]
    return clean(r, True) and "get_weather" not in names, r


GROUPS = [("none", g_none), ("required", g_required), ("named", g_named), ("json_object", g_json_object),
          ("json_schema", g_json_schema), ("schema_tools", g_schema_tools), ("anthropic", g_anthropic),
          ("literal", g_literal), ("literal_args", g_literal_args), ("sentinel", g_sentinel)]
failed = 0
for name, fn in GROUPS:
    if ONLY and name not in ONLY:
        continue
    good, bad = 0, []
    for i in range(N):
        try:
            ok, r = fn(i)
        except Exception as e:
            ok, r = False, {"exception": "%s: %s" % (type(e).__name__, e)}
        good += ok
        if not ok:
            bad.append((i, r))
    print("%-13s %d/%d" % (name, good, N), flush=True)
    for i, r in bad[:4]:
        print("   #%d %s" % (i, json.dumps(r, ensure_ascii=False)[:700]), flush=True)
    failed += good != N
sys.exit(failed)
