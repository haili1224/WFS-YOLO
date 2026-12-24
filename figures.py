import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser(description="Draw the five manuscript figures")
parser.add_argument("root", type=Path)
root = parser.parse_args().root
(root / "figures").mkdir(exist_ok=True)
ink = "#142f46"
blue = "#235a8b"
teal = "#006f69"
rust = "#994418"
pale = "#e7f1fa"
mint = "#d9f3ee"
warm = "#ffecd9"
grey = "#edf1f5"


def canvas(h):
    global im, d
    im = Image.new("RGB", (2100, h), "white")
    d = ImageDraw.Draw(im)


def txt(x, y, t, b=False, c=ink, sz=39, anchor="mm"):
    font = ImageFont.truetype("LiberationSans" + ("-Bold" if b else "-Regular") + ".ttf", sz)
    d.multiline_text((x, y), t, font=font, anchor=anchor, fill=c, align="center", spacing=9)


def box(x, y, w, t, fill=pale, h=152):
    color = {pale: blue, mint: teal, warm: rust, grey: ink}[fill]
    d.rounded_rectangle(
        (x - w // 2, y - h // 2, x + w // 2, y + h // 2), 18, fill, outline=color, width=3
    )
    txt(x, y, t, True, color)


def path(*p):
    d.line(p, fill=ink, width=5, joint="curve")
    (x, y), (u, v) = p[-1], p[-2]
    a = (x > u) - (x < u)
    b = (y > v) - (y < v)
    d.polygon(
        [
            (x, y),
            (x - 24 * a - 12 * b, y - 24 * b + 12 * a),
            (x - 24 * a + 12 * b, y - 24 * b - 12 * a),
        ],
        ink,
    )


def save(i):
    im.save(root / "figures" / f"Fig{i}.tif", compression="tiff_lzw", dpi=(300, 300))


def row(y, items):
    step = 2020 / len(items)
    for i, (t, f) in enumerate(items):
        x = int(40 + step * (i + 0.5))
        box(x, y, int(step - 72), t, f)
        if i:
            path((int(x - step / 2 - 36), y), (int(x - step / 2 + 36), y))


canvas(1230)
txt(60, 55, "A    Multiscale prediction", True, blue, 46, "lm")
for x, t in [(280, "Backbone"), (1040, "Feature fusion"), (1820, "Prediction maps")]:
    txt(x, 164, t, True)
for i, (n, c) in enumerate([(4, 128), (8, 256), (16, 128), (32, 512)]):
    y = 285 + i * 163
    box(280, y, 440, f"S{i + 2}   /   stride {n}", mint if i == 3 else pale, 110)
    if i:
        path((280, y - 108), (280, y - 55))
    path((500, y), (738, y))
    path((1342, y), (1580, y))
    box(1820, y, 480, f"P{i + 2}   /   {c} channels", grey, 110)
box(
    1040,
    530,
    600,
    "Top-down upsampling\n\nFeature concatenation\n\nBottom-up aggregation\n\nC3 refinement",
    pale,
    600,
)
txt(60, 926, "B    Deepest backbone stage (S5)", True, teal, 46, "lm")
row(
    1090,
    [
        ("Stride 32\nfeatures", grey),
        ("WD-XSS", mint),
        ("WAttBlock", mint),
        ("SPPF", pale),
        ("FSFE", mint),
    ],
)
save(1)


def branches(start, a, b, end):
    box(220, 480, 390, start, grey, 220)
    for y, t, f in [(260, a, mint), (700, b, warm)]:
        path((415, 480), (500, 480), (500, y), (619, y))
        box(1050, y, 860, t, f, 265)
        path((1480, y), (1580, y), (1580, 480), (1685, 480))
    box(1880, 480, 390, end, pale, 220)


canvas(1200)
txt(45, 55, "A    Learned analysis and synthesis", True, blue, 46, "lm")
branches(
    "Input X\nFour filters",
    "LL    /    Context\nNormalization and selective scan",
    "LH, HL, HH    /    Local detail\nProject, convolve and split",
    "Synthesis\nSum and crop",
)
txt(45, 908, "B    Residual refinement", True, blue, 46, "lm")
row(
    1070,
    [
        ("Synthesized\nfeatures", pale),
        ("Add input X\nto obtain Y", grey),
        ("Normalize\nand apply FFN", mint),
        ("Add Y", grey),
        ("Output", pale),
    ],
)
save(2)
canvas(1200)
txt(45, 55, "A    Gates derived from the same four bands", True, blue, 46, "lm")
branches(
    "Convolutions\nand analysis",
    "Channel gate\nPool LL and absolute detail maps\nProject, weight and sum",
    "Spatial gate\nMean absolute detail by channel\nResize and convolve (7 × 7)",
    "Two sigmoid\ngates",
)
txt(45, 908, "B    Sequential weighting", True, blue, 46, "lm")
row(
    1070,
    [
        ("Convolved\nfeatures", grey),
        ("Multiply by\nchannel gate", mint),
        ("Multiply by\nspatial gate", warm),
        ("Add original\ninput", pale),
    ],
)
save(3)
canvas(1350)
txt(45, 55, "A    Spectral descriptor and channel gain", True, blue, 46, "lm")
row(
    210,
    [
        ("FFT of X", pale),
        ("Mean\nmagnitude", pale),
        ("1 × 1 conv\nBN, SiLU", mint),
        ("1 × 1 conv\nSigmoid", mint),
        ("Gain g\n1 + weight", grey),
    ],
)
txt(45, 410, "B    Equivalent scaling routes", True, blue, 46, "lm")
txt(58, 559, "Original", True, blue, 40, "lm")
txt(58, 762, "Direct", True, teal, 40, "lm")
for y, xs in [
    (559, [(535, "FFT of X"), (1140, "Scale bins by g"), (1745, "Inverse FFT")]),
    (762, [(535, "Input X"), (1140, "Scale X by g"), (1745, "Scaled features")]),
]:
    for i, (x, t) in enumerate(xs):
        box(x, y, 500, t, pale if y == 559 else mint, 135)
        if i:
            path((x - 355, y), (x - 250, y))
txt(45, 939, "C    Spatial gating and fusion", True, blue, 46, "lm")
row(
    1095,
    [
        ("Scaled\nfeatures", grey),
        ("Multiply by\nspatial gate", warm),
        ("Join spatial\nbranch", mint),
        ("1 × 1 conv", pale),
        ("Add X", grey),
    ],
)
txt(1050, 1260, "X denotes the aligned input. The spatial branch and gate both receive X.")
save(4)
canvas(960)
with (root / "validation_summary.csv").open() as source:
    v = list(csv.DictReader(source))[:3]
for j, (title, key, mx, c) in enumerate(
    [
        ("A    False positives per image", "FP_per_image", 40, blue),
        ("B    Recall (%)", "recall_pct", 80, teal),
    ]
):
    x = 1050 * j + 120
    txt(x - 80, 64, title, True, c, 45, "lm")
    for q in range(5):
        y = 752 - 145 * q
        d.line((x, y, x + 882, y), fill="#bdc9d4", width=3)
        txt(x - 18, y, str(mx * q // 4), False, ink, 38, "rm")
    for i, k in enumerate(["0–49", "50–99", "≥100"]):
        u = x + 147 + 294 * i
        z = float(v[i][key])
        top = round(752 - 580 * z / mx)
        d.rectangle([u - 80, top, u + 80, 752], fill=c)
        txt(u, top - 40, f"{z:.2f}", True, c)
        txt(u, 803, k)
    txt(x + 441, 900, "Labeled objects per image", True)
save(5)
