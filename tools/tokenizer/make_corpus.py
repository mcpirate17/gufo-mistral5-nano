#!/usr/bin/env python3
"""Deterministic corpus for the tokenizer check: one hex-encoded string per line.

    make_corpus.py OUT [FILE ...]

FILEs (prompts, source files) are added whole and in pieces.
"""
import random
import sys

rng = random.Random(20261218)
cases = []


def add(text):
    cases.append(text if isinstance(text, bytes) else text.encode("utf-8", "surrogatepass"))


# Hand-written cases.
for text in [
    "", " ", "  ", "\n", "\r\n", "\t", "a", "A", "Hello, world!", "Hello  world",
    "hello\nworld\n\nagain\n", "   leading", "trailing   ", "tabs\t\tand\tspaces  \n  x",
    "CamelCaseWordsHere and snake_case_words and SCREAMING_CASE", "HTTPServer XMLHttpRequest iPhone",
    "don't can't I'm we're they've he'll she'd", "x = y + 1; // comment", "a/b/c//d\n/e", "!!!\n\n???///\n",
    "https://example.com/path?q=1&r=two#frag", "email@example.com", "C:\\Users\\name\\file.txt",
    "def f(x):\n    return x * 2\n", "#include <stdio.h>\nint main(void) { return 0; }\n",
    "{\"key\": [1, 2.5, -3e10, true, null]}", "<div class=\"a\">text</div>", "SELECT * FROM t WHERE id = 42;",
    "price: $1,234,567.89 (approx.)", "3.14159265358979", "2026-12-18T09:41:58-05:00", "0x1F 0b1010 1e-9",
    "v1.2.3-rc4+build.567", "١٢٣٤٥٦٧ ௧௨௩ ①②③ Ⅷ ⅷ ½ ²", "１２３４５ fullwidth", "a1b22c333d4444e55555",
    "naïve café résumé Ångström ÉCOLE École", "Straße ẞ ǅ ǆ Ǆ", "Привет, мир! ПРИВЕТ Мир",
    "Γειά σου Κόσμε", "שלום עולם", "مرحبا بالعالم ١٢٣", "नमस्ते दुनिया", "สวัสดีชาวโลก", "你好，世界！",
    "こんにちは世界、カタカナ", "안녕하세요 세계", "e\u0301 a\u0308\u0304 \u0301alone", "\u0345 \u0301\u0302",
    "emoji 😀😃 👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️", "math ∑∫√∞ ≤≥ ± × ÷", "arrows → ← ↑ ↓ ⇒", "quotes “double” ‘single’ «guillemets»",
    "nbsp\u00a0here thin\u2009space ideographic\u3000space nel\u0085 ls\u2028 ps\u2029 zwsp\u200b zwj\u200d",
    "\ufeffBOM start", "control \x00 \x01 \x1f \x7f chars", "\x0b\x0c vertical", "mixedÄscii ÄB aÄ Äa ÄÄ aa AA aA Aa AaA aAa",
    "ⓐⓑⒶⒷ ᵃᵇ ªº ʰ", "[INST]", "[INST] hi [/INST]", "<s>[INST]Hello[/INST]Hi</s>", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Boston\"}",
    "[THINK]reasoning here[/THINK]answer", "[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][INST]2+2?[/INST]",
    "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS][{\"type\": \"function\"}][/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]42[/TOOL_RESULTS]", "[IMG][IMG][IMG_BREAK][IMG][IMG_END]", "<unk><pad><s></s>", "<SPECIAL_20><SPECIAL_999><SPECIAL_1000>",
    "[INST][INST]", "[[INST]]", "[INST", "INST]", "[ INST ]", "[inst]", "[/INST][INST]", " [INST] ", "x[THINK]y[/THINK]z",
    "[CALL_ID]abc123[TOOL_CONTENT]", "<SPECIAL_2", "<SPECIAL_20", "<<s>>", "</s></s>", "[PREFIX]a[MIDDLE]b[SUFFIX]c",
    "Ġ Ċ ĉ Ā literal byte-map characters", "\ud800 lone surrogate", "tail\n", "tail\n\n", "tail \n \n ", "a \n b", "a\n b", "a \nb",
    " \n", "\n ", " \n ", "  \n\n  ", "\r", "\r\r\n\n", "x\r\ny\rz", "a /b", "a /\nb", " /", "//", " //\n\n", "a.\nb", "a.\n\nb", "a. \nb",
]:
    add(text)

# Digit runs of every length, alone and embedded.
for n in range(1, 41):
    digits = "".join(rng.choice("0123456789") for _ in range(n))
    add(digits)
    add("n=" + digits + " ok")
    add(" " + digits + "." + digits[: n // 2 + 1])
for n in (100, 1000, 3001):
    add("7" * n)
add("١٢٣٤٥٦٧٨٩٠" * 3 + "1234")
add("12٣٤5６7")

# Whitespace runs.
for n in range(1, 34):
    add(" " * n)
    add(" " * n + "x")
    add("x" + " " * n + "y")
    add("x" + " " * n + "\n" + " " * (n % 5) + "y")
    add("\n" * n)
    add("\t" * n + "z")
add(" " * 5000 + "end")

# Invalid UTF-8.
for raw in [b"\xff", b"\x80", b"abc\xc3", b"\xc3\x28", b"\xe2\x82", b"\xe2\x82\x28", b"\xf0\x9f\x98", b"\xf0\x28\x8c\xbc",
            b"\xc0\xaf", b"\xe0\x80\xaf", b"\xf4\x90\x80\x80", b"\xf8\x88\x80\x80\x80", b"ok \xff\xfe mid \x80\x81 end",
            b"\xed\xa0\x80", b"12\xff34", b"[INST]\xff[/INST]"]:
    add(raw)

# Random strings over alphabets chosen to stress the splitter.
pools = [
    "abcXYZ019 \n\t.,!?/-_'\"()[]{}<>",
    "aAbB zZ01 23456789  \n\r\t",
    "éÉßñÑøØ aA1 ٣४ \u0301\u0308",
    "漢字かなカナ한글 abc 123 ，。！",
    "абвАБВ αβγΑΒΓ אבג ابت 12",
    "😀👍🏽❤️→∑± $€£ +-*/=",
    "[]INST/THINK<>s_ SPECIAL20",
    " \n\r\t\u00a0\u2003\u3000\u0085/",
    "ǅǄǆⅧⅷⓐⒶ\u0345ªº²½\u200b\u200d\ufeff",
]
for pool in pools:
    for _ in range(260):
        n = rng.randint(1, 40)
        add("".join(rng.choice(pool) for _ in range(n)))
for _ in range(400):
    n = rng.randint(1, 30)
    add("".join(chr(rng.choice([rng.randint(0, 0x7F), rng.randint(0x80, 0x24FF), rng.randint(0x2500, 0xD7FF),
                                 rng.randint(0xE000, 0xFFFF), rng.randint(0x10000, 0x10FFFF)])) for _ in range(n)))
for _ in range(200):
    add(bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 24))))
specials = ["[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "<s>", "</s>", "<unk>", "<pad>",
            "[IMG]", "<SPECIAL_21>", "<SPECIAL_300>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
words = ["hello", " world", "42", "\n", " ", "{\"a\": 1}", "Ünï", "/", "[", "]", "<", ">", "INST", "s"]
for _ in range(300):
    add("".join(rng.choice(specials + words) for _ in range(rng.randint(1, 12))))

# Files, whole and in pieces.
for path in sys.argv[2:]:
    data = open(path, "rb").read()
    add(data)
    text = data.decode("utf-8", "replace")
    for line in text.splitlines(keepends=True)[:400]:
        add(line)
    for _ in range(40):
        start = rng.randrange(max(1, len(text)))
        add(text[start:start + rng.randint(1, 2000)])

seen = set()
with open(sys.argv[1], "w") as out:
    for case in cases:
        if case in seen:
            continue
        seen.add(case)
        out.write((case.hex() or "-") + "\n")
print(len(seen), "strings")
