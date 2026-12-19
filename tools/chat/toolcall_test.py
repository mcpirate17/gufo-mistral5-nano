#!/usr/bin/env python3
"""Tool-call stress test for the Gufo Nano server. usage: nano-toolcall-test.py [URL]"""
import json, sys, urllib.request
URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8092") + "/v1/chat/completions"
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
TOOLS = [
    fn("get_weather", "Get the current weather for a city", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    fn("read_file", "Read a file from disk", {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, ["path"]),
    fn("run_shell", "Run a shell command and return its output", {"command": {"type": "string"}}, ["command"]),
    fn("search_code", "Search the repository for a regular expression", {"pattern": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"]),
    fn("write_file", "Write text to a file", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
]
SINGLE = [
    ("What's the weather in Boston right now?", "get_weather"), ("Weather in Tokyo in celsius please.", "get_weather"),
    ("Show me the first 20 lines of /etc/hostname.", "read_file"), ("Open src/main.rs so we can look at it.", "read_file"),
    ("List the files in the current directory.", "run_shell"), ("How much free disk space is there? Check with df.", "run_shell"),
    ("Find every use of the regex TODO\\(.*\\) in the Python files.", "search_code"), ("Where is the function parse_duration defined?", "search_code"),
    ("Create notes.txt containing the line: say \"hello\" {world} [x] \\n done", "write_file"),
    ("Write a file hello.py that prints Hello, World!", "write_file"),
    ("Run `git status` for me.", "run_shell"), ("Is it raining in São Paulo?", "get_weather"),
    ("Read the file named \"weird name }.txt\".", "read_file"), ("Search for the string '}]' in *.json files.", "search_code"),
    ("Write config.json with the content {\"a\": [1, 2, {\"b\": \"}\"}]}", "write_file"),
]
PARALLEL = [
    ("What's the weather in Boston and in Paris? Call the tool once per city, both in this turn.", 2),
    ("Read both README.md and LICENSE, in parallel.", 2),
    ("Run `uname -a` and also `uptime`, as two separate commands in the same turn.", 2),
    ("Get the weather for Rome, Oslo and Cairo, all at once.", 3),
    ("Search for 'foo' and separately for 'bar' at the same time.", 2),
]
def post(body, stream=False):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        if not stream:
            m = json.load(r)["choices"][0]
            return m["message"].get("content") or "", m["message"].get("tool_calls") or [], m.get("finish_reason")
        content, calls, finish = "", {}, None
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            c = json.loads(line[5:])["choices"]
            if not c: continue
            d = c[0].get("delta", {}); finish = c[0].get("finish_reason") or finish
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                e = calls.setdefault(tc.get("index", 0), {"function": {"name": "", "arguments": ""}})
                f = tc.get("function", {}); e["function"]["name"] += f.get("name") or ""; e["function"]["arguments"] += f.get("arguments") or ""
        return content, [calls[k] for k in sorted(calls)], finish
stats = {"requests": 0, "call_ok": 0, "stray": 0, "bad_args": 0, "no_call": 0, "wrong_count": 0, "finish_bad": 0}
def check(tag, prompt, want_name, want_n, seed, stream):
    content, calls, finish = post({"model": "mistral5-nano", "max_tokens": 1500, "tools": TOOLS, "seed": seed, "stream": stream,
                                   "reasoning_effort": "low", "messages": [{"role": "user", "content": prompt}]}, stream)
    stats["requests"] += 1; notes = []
    if not calls: stats["no_call"] += 1; notes.append("no call")
    ok = bool(calls)
    for c in calls:
        try:
            a = json.loads(c["function"]["arguments"]); assert isinstance(a, dict)
        except Exception: ok = False; stats["bad_args"] += 1; notes.append("bad args " + repr(c["function"]["arguments"])[:80])
        if want_name and c["function"]["name"] != want_name: notes.append("name " + c["function"]["name"])
    if calls and content.strip(): stats["stray"] += 1; notes.append("stray content " + repr(content)[:80])
    elif calls and content: notes.append("whitespace content " + repr(content))
    if calls and len(calls) != want_n: stats["wrong_count"] += 1; notes.append(f"{len(calls)} calls, wanted {want_n}")
    if calls and finish != "tool_calls": stats["finish_bad"] += 1; notes.append("finish " + str(finish))
    if ok and not (calls and content.strip()): stats["call_ok"] += 1
    print(f"{tag:10s} seed={seed} stream={int(stream)} calls={[c['function']['name'] for c in calls]} {'; '.join(notes)}", flush=True)
for i, (p, name) in enumerate(SINGLE):
    for seed in (1, 2):
        check(f"single{i}", p, name, 1, seed, stream=(seed == 2))
for i, (p, n) in enumerate(PARALLEL):
    for seed in (1, 2):
        check(f"par{i}", p, None, n, seed, stream=(seed == 2))
content, calls, finish = post({"model": "mistral5-nano", "max_tokens": 600, "tools": TOOLS, "seed": 1, "reasoning_effort": "low", "messages": [{"role": "user", "content": "What is 17*23? No tools needed."}]})
print("no-tool prompt:", repr(content)[:80], "calls", len(calls), finish)
print(json.dumps(stats))
