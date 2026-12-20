#!/usr/bin/env python3
"""Alternate turns of several long conversations on one Gufo Nano server and report, per turn,
how much of the prompt was read again. usage: interleave_test.py URL [N_CONV [TURNS [IMAGES]]]
Each conversation starts with a distinct document of a different length (about 10K-30K tokens).
A conversation that resumes from the RAM cache prefills only its new tokens."""
import base64, io, json, random, sys, time, urllib.request
URL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TURNS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
IMAGES = len(sys.argv) > 4 and sys.argv[4] == "images"

def post(body, timeout=1800):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def document(seed, lines):
    r = random.Random(seed)
    words = "alder basin copper delta ember flint grove harbor iris juniper kestrel lumen meadow nickel orchid pewter quartz raven sable thistle umber velvet willow xenon yarrow zephyr".split()
    out = []
    for i in range(lines):
        out.append(f"Entry {i}: code {r.randrange(10**6):06d}; " + " ".join(r.choice(words) for _ in range(12)) + ".")
    return "\n".join(out), out

def image(seed):
    from PIL import Image, ImageDraw
    r = random.Random(seed)
    im = Image.new("RGB", (640, 400), (r.randrange(256), r.randrange(256), r.randrange(256)))
    d = ImageDraw.Draw(im)
    word = f"TAG-{r.randrange(10**4):04d}"
    d.rectangle((40, 40, 600, 160), fill="white"); d.text((60, 80), word, fill="black")
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), word

convs = []
for c in range(N):
    text, lines = document(1000 + c, 350 + 350 * c)
    first = f"Here is ledger {c}.\n{text}\n\nWhat is the code of Entry 7? Reply with the code only."
    content = first
    tag = None
    if IMAGES:
        url, tag = image(c)
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": first + " Then give the tag written in the picture."}]
    convs.append({"messages": [{"role": "user", "content": content}], "lines": lines, "tag": tag})

rows = []
for t in range(TURNS):
    for c, cv in enumerate(convs):
        t0 = time.time()
        r = post({"model": "mistral5-nano", "temperature": 0, "max_tokens": 600, "messages": cv["messages"]})
        wall = time.time() - t0
        u = r["usage"]; g = u.get("gufo", {}); cc = g.get("component_cache", {})
        m = r["choices"][0]["message"]
        k = 7 + 13 * t
        want = cv["lines"][k].split("code ")[1][:6]
        ok = want in (m.get("content") or "")
        rows.append((t, c, u["prompt_tokens"], cc.get("prefilled_tokens"), cc.get("reuse"), cc.get("selected_tokens"),
                     cc.get("restored_bytes"), round(g.get("cache_restore_ms", 0), 1), round(g.get("ttft_ms", 0)), round(wall, 1), ok,
                     cc.get("global_ledger_bytes"), cc.get("global_ram_bytes")))
        print("turn %d conv %d prompt %6d prefilled %6s reuse %-8s selected %6s restored_bytes %11s restore_ms %7s ttft_ms %6s wall %5ss answer_ok %s ledger %s" % rows[-1][:12], flush=True)
        cv["messages"].append({"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or ""})
        k = 7 + 13 * (t + 1)
        cv["messages"].append({"role": "user", "content": f"And the code of Entry {k}? Code only."})
later = [r for r in rows if r[0] > 0]
full = [r for r in later if r[3] is None or r[3] > 0.2 * r[2]]
print(f"SUMMARY turns_after_first {len(later)} full_or_large_rereads {len(full)} answers_ok {sum(r[10] for r in rows)}/{len(rows)} "
      f"max_restore_ms {max(r[7] for r in later) if later else 0} max_ttft_ms {max(r[8] for r in later) if later else 0}")
