#!/usr/bin/env python3
"""End-to-end image check against a running server.

  image_test.py URL IMAGE_DIR [openai|anthropic] [MAX_TOKENS]

IMAGE_DIR is what make_images.py wrote: PNG files and cases.json (question and
expected substrings per image; `a|b` accepts either). Sends each image with
its question, prints the answer and whether every expected string is in it,
and ends with one JSON line of totals. Exit 1 when a case fails.
"""
import base64, json, sys, time, urllib.request

url, directory = sys.argv[1].rstrip("/"), sys.argv[2]
api = sys.argv[3] if len(sys.argv) > 3 else "openai"
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
cases = json.load(open(f"{directory}/cases.json"))
passed = 0
results = []
for case in cases:
    data = base64.b64encode(open(f"{directory}/{case['name']}.png", "rb").read()).decode()
    if api == "anthropic":
        body = {"model": "mistral5-nano", "max_tokens": cap, "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                    {"type": "text", "text": case["question"]}]}]}
        request = urllib.request.Request(url + "/v1/messages", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "x-api-key": "x",
                                          "anthropic-version": "2023-06-01"})
    else:
        body = {"model": "mistral5-nano", "max_tokens": cap, "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                    {"type": "text", "text": case["question"]}]}]}
        request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
    begin = time.time()
    try:
        reply = json.load(urllib.request.urlopen(request, timeout=900))
    except urllib.error.HTTPError as e:
        print(case["name"], "HTTP", e.code, e.read()[:300])
        results.append({"name": case["name"], "ok": False})
        continue
    seconds = time.time() - begin
    if api == "anthropic":
        answer = "".join(b.get("text", "") for b in reply["content"] if b["type"] == "text")
        prompt_tokens = reply["usage"]["input_tokens"]
    else:
        answer = reply["choices"][0]["message"].get("content") or ""
        prompt_tokens = reply["usage"]["prompt_tokens"]
    low = answer.lower()
    missing = [e for e in case["expect"] if not any(a.lower() in low for a in e.split("|"))]
    ok = not missing
    passed += ok
    results.append({"name": case["name"], "ok": ok})
    print(f"{'ok  ' if ok else 'FAIL'} {case['name']:13s} {prompt_tokens:5d} prompt tokens {seconds:6.1f} s"
          f"{'  missing ' + str(missing) if missing else ''}\n     {answer.strip()[:400]!r}")
print(json.dumps({"api": api, "cases": len(cases), "passed": passed,
                  "failed": [r["name"] for r in results if not r["ok"]]}))
sys.exit(0 if passed == len(cases) else 1)
