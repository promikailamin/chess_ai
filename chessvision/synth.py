"""Synthetic chess screenshot generator: unlimited labelled data from the theme assets."""
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .common import PIECES

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Themes:
    def __init__(self, holdout=(), only=None):
        """holdout: piece/board names to exclude. only: use just these piece sets."""
        holdout = set(holdout)
        self.boards = [Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS)
                       for p in sorted((ASSETS / "boards").glob("*.png")) if p.stem not in holdout]
        names = sorted(d for d in os.listdir(ASSETS / "pieces") if d not in holdout)
        if only:
            names = list(only)
        self.sets = [[Image.open(ASSETS / "pieces" / n / f"{p}.png").convert("RGBA") for p in PIECES]
                     for n in names]


def _color(rng, lo=0, hi=255):
    return tuple(int(v) for v in rng.integers(lo, hi + 1, 3))


def _background(rng, w, h):
    base = _color(rng, 15, 70) if rng.random() < .7 else _color(rng, 150, 250)
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(3, 25))):      # fake UI panels, buttons, text
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        bw, bh = int(rng.integers(10, max(11, w // 2))), int(rng.integers(6, max(7, h // 8)))
        d.rounded_rectangle((x, y, x + bw, y + bh), radius=4, fill=_color(rng))
        d.text((x + 3, y + 2), "1. e4 e5  10:00", font=_font(int(rng.integers(9, 20))), fill=_color(rng))
    return img


def random_position(rng):
    """8x8 class ids in image order. Deliberately not limited to legal positions."""
    if rng.random() < .08:
        back = [4, 2, 3, 5, 6, 3, 2, 4]
        return np.array([[v + 6 for v in back], [7] * 8] + [[0] * 8] * 4 + [[1] * 8, back])
    fill = rng.uniform(.08, .75)
    return np.where(rng.random((8, 8)) < fill, rng.integers(1, 13, (8, 8)), 0)


def render(rng, themes, labels=None, flipped=None, degrade=True):
    """Returns (screenshot, (x0, y0, side), labels 8x8 in image order, rank digit state).

    Rank state per left corner (top, bottom): 0 = shows '1', 1 = shows '8', 2 = none.
    """
    labels = random_position(rng) if labels is None else labels
    flipped = bool(rng.random() < .5) if flipped is None else flipped
    s = int(rng.integers(30, 141))
    side = s * 8

    if rng.random() < .15:                                   # tight crop of the board
        ml, mr, mt, mb = (int(v) for v in rng.integers(0, max(2, s // 8), 4))
    else:                                                    # phone / desktop screenshot
        ex = int(rng.integers(0, side)) if rng.random() < .5 else int(rng.integers(0, s))
        ey = int(rng.integers(0, side)) if rng.random() < .5 else int(rng.integers(0, s))
        ml, mt = int(rng.integers(0, ex + 1)), int(rng.integers(0, ey + 1))
        mr, mb = ex - ml, ey - mt
    img = _background(rng, side + ml + mr, side + mt + mb)
    x0, y0 = ml, mt

    if rng.random() < .82:
        board = themes.boards[rng.integers(len(themes.boards))].resize((side, side), Image.BILINEAR)
    else:                                                    # unseen flat colour themes
        light, dark = _color(rng, 160, 255), _color(rng, 30, 180)
        board = Image.new("RGB", (side, side), light)
        bd = ImageDraw.Draw(board)
        for r in range(8):
            for c in range(8):
                if (r + c) % 2:
                    bd.rectangle((c * s, r * s, (c + 1) * s - 1, (r + 1) * s - 1), fill=dark)
    img.paste(board, (x0, y0))

    def box(r, c):
        return (x0 + c * s, y0 + r * s, x0 + (c + 1) * s - 1, y0 + (r + 1) * s - 1)

    over = Image.new("RGBA", img.size)                       # last move / selection / check
    d = ImageDraw.Draw(over)
    for _ in range(int(rng.integers(0, 5))):
        r, c = rng.integers(0, 8, 2)
        d.rectangle(box(r, c), fill=_color(rng) + (int(rng.integers(70, 180)),))
    img.paste(over, (0, 0), over)

    digits = [2, 2]
    if rng.random() < .7:                                    # board coordinates
        d, f = ImageDraw.Draw(img), _font(max(8, int(s * rng.uniform(.18, .27))))
        for i in range(8):
            rank = i + 1 if flipped else 8 - i
            ink = _color(rng, 0, 110) if (i % 2 == 0) else _color(rng, 180, 255)
            d.text((x0 + s * .05, y0 + i * s + s * .03), str(rank), font=f, fill=ink)
            d.text((x0 + i * s + s * .78, y0 + side - s * .28),
                   ("hgfedcba" if flipped else "abcdefgh")[i], font=f, fill=ink)
        digits = [0, 1] if flipped else [1, 0]

    pset = themes.sets[rng.integers(len(themes.sets))]
    cache = {}
    for r in range(8):                                       # top to bottom: tall pieces overlap upward
        for c in range(8):
            v = int(labels[r, c])
            if not v:
                continue
            if v not in cache:
                p = pset[v - 1]
                cache[v] = p.resize((s, max(1, round(s * p.height / p.width))), Image.LANCZOS)
            p = cache[v]
            img.paste(p, (x0 + c * s, y0 + (r + 1) * s - p.height), p)

    over = Image.new("RGBA", img.size)                       # move dots, capture rings, arrows
    d = ImageDraw.Draw(over)
    if rng.random() < .3:
        for _ in range(int(rng.integers(1, 8))):
            r, c = rng.integers(0, 8, 2)
            b = box(r, c)
            if labels[r, c]:
                d.ellipse(b, outline=(0, 0, 0, 60), width=max(2, s // 12))
            else:
                m = s * .34
                d.ellipse((b[0] + m, b[1] + m, b[2] - m, b[3] - m), fill=(0, 0, 0, 60))
    if rng.random() < .25:
        for _ in range(int(rng.integers(1, 4))):
            a, b = rng.integers(0, 8, 2) * s + s / 2, rng.integers(0, 8, 2) * s + s / 2
            a, b = a + (x0, y0), b + (x0, y0)
            col = _color(rng) + (int(rng.integers(110, 210)),)
            d.line((*a, *b), fill=col, width=max(3, s // 6))
            d.ellipse((*(b - s * .2), *(b + s * .2)), fill=col)
    img.paste(over, (0, 0), over)

    if degrade:
        if rng.random() < .5:
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(.75, 1.2))
        if rng.random() < .5:
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(.8, 1.2))
        if rng.random() < .2:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.0)))
        if rng.random() < .5:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=int(rng.integers(45, 96)))
            img = Image.open(buf).convert("RGB")
    return img, (x0, y0, side), labels, digits
