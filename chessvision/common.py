"""Shared constants and image helpers (numpy + Pillow only)."""
import numpy as np
from PIL import Image

PIECES = ["wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk"]
CLASSES = ["empty"] + PIECES
FEN_CHARS = [""] + list("PNBRQKpnbrqk")
SQ_W, SQ_H = 48, 72      # square crop: one square plus half a square above (tall 3D pieces)
LOC_SIZE = 256           # board locator input
HEAT = LOC_SIZE // 4     # locator heatmap size
ORI = 32                 # coordinate-label crop


def to_tensor(arr):
    """HWC uint8 (or NHWC) -> CHW float32, normalised."""
    x = (np.asarray(arr, dtype=np.float32) / 255.0 - 0.5) / 0.25
    return np.moveaxis(x, -1, -3).copy()


def letterbox(img):
    """Fit an image inside LOC_SIZE x LOC_SIZE. Returns (image, scale, dx, dy)."""
    k = LOC_SIZE / max(img.size)
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    out = Image.new("RGB", (LOC_SIZE, LOC_SIZE), (0, 0, 0))
    dx, dy = (LOC_SIZE - w) // 2, (LOC_SIZE - h) // 2
    out.paste(img.resize((w, h), Image.BILINEAR), (dx, dy))
    return out, k, dx, dy


def pad_edges(img, pad):
    a = np.asarray(img)
    return Image.fromarray(np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge"))


def square_crops(img, x0, y0, side, cells, jitter=None):
    """Crops for (row, col) cells in image order. jitter: rng used during training."""
    s = side / 8
    pad = int(s) + 2
    padded = pad_edges(img, pad)
    out = []
    for r, c in cells:
        jx = jy = 0.0
        k = 1.0
        if jitter is not None:
            jx, jy = jitter.uniform(-.05, .05) * s, jitter.uniform(-.05, .05) * s
            k = jitter.uniform(.96, 1.04)
        cx = x0 + (c + .5) * s + jx + pad
        bottom = y0 + (r + 1) * s + jy + pad
        box = (cx - s * k / 2, bottom - 1.5 * s * k, cx + s * k / 2, bottom)
        out.append(np.asarray(padded.resize((SQ_W, SQ_H), Image.BILINEAR, box=box)))
    return np.stack(out)


def label_crops(img, x0, y0, side):
    """Top-left corner of the two left-column squares where rank digits are drawn."""
    s = side / 8
    return np.stack([
        np.asarray(img.resize((ORI, ORI), Image.BILINEAR,
                              box=(max(0, x0), max(0, y), min(img.width, x0 + .4 * s),
                                   min(img.height, y + .4 * s))))
        for y in (y0, y0 + 7 * s)])
