#!/usr/bin/env python3
"""Synthetic test images for the vision path: make_images.py OUT_DIR
Writes each image as PNG (for the server) and binary PPM (for the encoder
check and tools/vision/llama_mm_ref.cpp), plus cases.json with what a model
should read or see in it. Nothing is downloaded."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
cases = []

def save(name, im, question, expect):
    im = im.convert("RGB")
    im.save(os.path.join(out, name + ".png"))
    im.save(os.path.join(out, name + ".ppm"))
    cases.append({"name": name, "size": im.size, "question": question, "expect": expect})

def text_image(name, size, lines, fs, fg="black", bg="white", font=FONT):
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font, fs)
    y = fs // 2
    for line in lines:
        d.text((fs // 2, y), line, fill=fg, font=f)
        y += int(fs * 1.4)
    return im

save("text_word", text_image("w", (448, 140), ["PELICAN 4721"], 48),
     "What text is written in this image? Reply with the text only.", ["PELICAN", "4721"])
save("text_lines", text_image("l", (700, 300), ["Invoice #88317", "Total due: 245.90 EUR", "Pay by 14 March"], 40),
     "Read the image. What is the total due and the invoice number?", ["88317", "245.90"])
save("text_dark", text_image("d", (616, 168), ["quartz-falcon-93"], 52, fg="yellow", bg="navy"),
     "What is the code shown in this image? Reply with the code only.", ["quartz-falcon-93"])
save("code", text_image("c", (840, 280), ["def area(r):", "    return 3.14159 * r * r", "print(area(7))"], 34, font=MONO),
     "What is the name of the function defined in this image, and what argument is it called with?", ["area", "7"])

im = Image.new("RGB", (560, 420), "white"); d = ImageDraw.Draw(im)
d.ellipse((40, 60, 240, 260), fill="red"); d.rectangle((320, 80, 500, 260), fill="blue")
save("shapes_two", im, "Describe the shapes in this image and their colours.", ["red", "circle", "blue", "square"])

im = Image.new("RGB", (392, 700), "white"); d = ImageDraw.Draw(im)
d.polygon([(196, 60), (60, 300), (332, 300)], fill="green"); d.rectangle((96, 400, 296, 600), fill="orange")
save("shapes_tall", im, "Which shape is above the other in this image, and what colours are they?", ["green", "triangle", "orange"])

im = Image.new("RGB", (900, 200), "black"); d = ImageDraw.Draw(im)
for i, c in enumerate(["red", "yellow", "green", "blue"]):
    d.ellipse((60 + i * 210, 40, 180 + i * 210, 160), fill=c)
save("dots_wide", im, "How many circles are in this image, and what are their colours from left to right?", ["four|4", "red", "yellow", "green", "blue"])

im = Image.new("RGB", (800, 600), "white"); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 26)
vals = [("Q1", 30, "gray"), ("Q2", 55, "gray"), ("Q3", 90, "crimson"), ("Q4", 40, "gray")]
d.line((80, 520, 760, 520), fill="black", width=3); d.line((80, 60, 80, 520), fill="black", width=3)
for i, (lab, v, c) in enumerate(vals):
    x = 140 + i * 150
    d.rectangle((x, 520 - v * 4.5, x + 90, 520), fill=c)
    d.text((x + 22, 530), lab, fill="black", font=f); d.text((x + 25, 520 - v * 4.5 - 34), str(v), fill="black", font=f)
d.text((250, 14), "Sales by quarter", fill="black", font=f)
save("chart", im, "This is a bar chart. Which quarter has the highest value and what is that value?", ["Q3", "90"])

im = Image.new("RGB", (1600, 900), (240, 240, 240)); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 44)
d.rectangle((0, 0, 1600, 90), fill=(40, 60, 120)); d.text((30, 20), "Dashboard - build 5.2.17", fill="white", font=f)
d.rectangle((100, 200, 700, 500), fill="white", outline="black", width=4); d.text((130, 230), "Errors today: 13", fill="red", font=f)
d.rectangle((900, 200, 1500, 500), fill="white", outline="black", width=4); d.text((930, 230), "Uptime: 99.2%", fill="green", font=f)
save("screenshot", im, "From this screenshot: what is the build number, how many errors today, and what is the uptime?", ["5.2.17", "13", "99.2"])

im = Image.new("RGB", (2000, 2000), "white"); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 160)
d.rectangle((200, 200, 1800, 900), fill="purple"); d.text((330, 1200), "ZEBRA 608", fill="black", font=f)
save("large_square", im, "What colour is the rectangle and what text is below it?", ["purple", "ZEBRA", "608"])

im = Image.new("RGB", (40, 40), "red")
save("tiny_red", im, "What single colour fills this image? One word.", ["red"])

im = Image.new("RGB", (333, 517), "white"); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 60)
d.text((40, 60), "7 + 5", fill="black", font=f); d.ellipse((90, 260, 250, 420), outline="teal", width=14)
save("odd_size", im, "What arithmetic expression is written in the image, and what colour is the ring below it?", ["7 + 5|7+5", "teal|green|cyan|turquoise"])

json.dump(cases, open(os.path.join(out, "cases.json"), "w"), indent=1)
print(len(cases), "images")
