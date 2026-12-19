#!/usr/bin/env python3
"""Image input formats and layouts against a running server (needs Pillow).

  format_test.py URL [openai|anthropic] [PHOTO.jpg=word1|word2 ...]

Generates its images: the same line of text as JPEG, lossy and lossless WebP, PNG with an alpha channel
(over transparent white and over transparent black), a JPEG stored rotated with an EXIF orientation,
several images in one request, and an image in a late turn of a longer conversation. Each PHOTO is a
photograph on this machine with the words one of which the description must hold. Prints one line per
case and a JSON total; exit 1 when a case fails. Cases marked (info) never fail the run.
"""
import base64, io, json, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

url = sys.argv[1].rstrip("/")
api = sys.argv[2] if len(sys.argv) > 2 else "openai"
photos = [a.split("=", 1) for a in sys.argv[3:]]


def font(size):
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text_image(text, size=(640, 200), fg=(10, 10, 10), bg=(255, 255, 255), mode="RGB"):
    im = Image.new(mode, size, bg)
    ImageDraw.Draw(im).text((30, 60), text, fill=fg, font=font(64))
    return im


def enc(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def part(data, mime):
    b64 = base64.b64encode(data).decode()
    if api == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
    return {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, b64)}}


def ask(messages, cap=1500):
    if api == "anthropic":
        body = {"model": "mistral5-nano", "max_tokens": cap, "temperature": 0, "messages": messages}
        req = urllib.request.Request(url + "/v1/messages", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-api-key": "x", "anthropic-version": "2023-06-01"})
    else:
        body = {"model": "mistral5-nano", "max_tokens": cap, "temperature": 0, "messages": messages}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=900))
    except urllib.error.HTTPError as e:
        return "HTTP %d %s" % (e.code, e.read()[:200].decode("utf-8", "replace")), time.time() - t, None
    if api == "anthropic":
        return "".join(b.get("text", "") for b in d.get("content", []) if b["type"] == "text"), time.time() - t, d.get("usage", {}).get("input_tokens")
    return d["choices"][0]["message"].get("content") or "", time.time() - t, d.get("usage", {}).get("prompt_tokens")


def user(parts, text):
    return {"role": "user", "content": parts + [{"type": "text", "text": text}]}


Q = "What text is written in this image? Answer with the text only."
cases = []
im = text_image("LEMON 4812")
cases.append(("jpeg", [user([part(enc(im, "JPEG", quality=85), "image/jpeg")], Q)], ["LEMON 4812"], False))
cases.append(("jpeg_progressive", [user([part(enc(im, "JPEG", quality=80, progressive=True), "image/jpeg")], Q)], ["LEMON 4812"], False))
cases.append(("jpeg_grey", [user([part(enc(im.convert("L"), "JPEG", quality=85), "image/jpeg")], Q)], ["LEMON 4812"], False))
cases.append(("webp_lossy", [user([part(enc(im, "WEBP", quality=80), "image/webp")], Q)], ["LEMON 4812"], False))
cases.append(("webp_lossless", [user([part(enc(im, "WEBP", lossless=True), "image/webp")], Q)], ["LEMON 4812"], False))
a = text_image("PEAR 7730", bg=(255, 255, 255, 0), fg=(10, 10, 10, 255), mode="RGBA")
cases.append(("png_alpha_over_white", [user([part(enc(a, "PNG"), "image/png")], Q)], ["PEAR 7730"], False))
a = text_image("PLUM 2264", bg=(0, 0, 0, 0), fg=(10, 10, 10, 255), mode="RGBA")
cases.append(("png_alpha_over_black (info)", [user([part(enc(a, "PNG"), "image/png")], Q)], ["PLUM 2264"], True))
a = text_image("FIG 9051", bg=(255, 255, 255, 0), fg=(10, 10, 10, 255), mode="RGBA")
cases.append(("webp_alpha", [user([part(enc(a, "WEBP", lossless=True), "image/webp")], Q)], ["FIG 9051"], False))
p = text_image("KIWI 3306").convert("P", palette=Image.ADAPTIVE, colors=16)
cases.append(("png_palette", [user([part(enc(p, "PNG"), "image/png")], Q)], ["KIWI 3306"], False))
# Stored rotated: the pixels are the upright image turned 90 degrees clockwise... orientation 6 says "rotate 90 CW to show".
up = text_image("MANGO 5178")
stored = up.rotate(90, expand=True)  # counter-clockwise; a viewer applying orientation 6 turns it back
ex = Image.Exif()
ex[0x0112] = 6
cases.append(("jpeg_exif_rotated", [user([part(enc(stored, "JPEG", quality=90, exif=ex.tobytes()), "image/jpeg")], Q)], ["MANGO 5178"], False))
words = ["RIVER", "STONE", "CLOUD", "EMBER"]
many = [part(enc(text_image(w, size=(420, 180)), "PNG" if i % 2 else "JPEG"), "image/png" if i % 2 else "image/jpeg") for i, w in enumerate(words)]
cases.append(("four_images", [user(many, "Each image shows one word. List the four words in the order of the images, separated by commas.")], ["RIVER, STONE, CLOUD, EMBER"], False))
cases.append(("three_images_pick", [user(many[:3], "Each image shows one word. What word is in the second image? Answer with the word only.")], ["STONE"], False))
history = []
for i in range(8):
    history.append({"role": "user", "content": [{"type": "text", "text": "Remember fact %d: the warehouse in sector %d stores %d crates of part P-%d. Reply with OK." % (i, i + 3, 40 + 7 * i, 900 + i)}]})
    history.append({"role": "assistant", "content": [{"type": "text", "text": "OK"}] if api == "anthropic" else "OK"})
late = history + [user([part(enc(text_image("OLIVE 6642"), "JPEG", quality=85), "image/jpeg")],
                       "What text is in this image, and how many crates does the warehouse in sector 5 store? Answer as: TEXT / NUMBER")]
cases.append(("image_in_late_turn", late, ["OLIVE 6642", "54"], False))
for path, wordlist in photos:
    data = open(path, "rb").read()
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    cases.append(("photo " + path.rsplit("/", 1)[-1], [user([part(data, mime)], "Describe this photograph in one or two sentences.")], [wordlist], False))

passed = failed = 0
for name, messages, expect, info in cases:
    answer, secs, tokens = ask(messages)
    low = answer.lower().replace(" ,", ",")
    ok = all(any(alt.lower() in low for alt in e.split("|")) for e in expect)
    print("%s %-30s %5.1fs in=%s  %r" % ("PASS" if ok else ("info" if info else "FAIL"), name, secs, tokens, answer[:160]), flush=True)
    if ok:
        passed += 1
    elif not info:
        failed += 1
print(json.dumps({"api": api, "cases": len(cases), "passed": passed, "failed": failed}))
sys.exit(1 if failed else 0)
