"""Turns rendered screenshots into training samples for the three models."""
import numpy as np
from PIL import Image

from .common import HEAT, label_crops, letterbox, square_crops, to_tensor
from .synth import Themes, render


def zoom(rng, img, box):
    """Crop loosely around the board, as the second locator pass does at inference."""
    x0, y0, side = box
    m = side * rng.uniform(.02, .2, 4)
    l, t = max(0, int(x0 - m[0])), max(0, int(y0 - m[1]))
    r, b = min(img.width, int(x0 + side + m[2])), min(img.height, int(y0 + side + m[3]))
    return img.crop((l, t, r, b)), (x0 - l, y0 - t, side)


def locator_sample(rng, themes):
    img, box, _, _ = render(rng, themes)
    if rng.random() < .4:
        img, box = zoom(rng, img, box)
    boxed, k, dx, dy = letterbox(img)
    x0, y0, side = box
    pts = [(x0 * k + dx, y0 * k + dy), ((x0 + side) * k + dx, (y0 + side) * k + dy)]
    g = np.arange(HEAT) + .5
    maps = []
    for px, py in pts:
        h = np.exp(-((g[None, :] - px / 4) ** 2 + (g[:, None] - py / 4) ** 2) / (2 * 1.2 ** 2))
        maps.append(h / h.sum())
    return to_tensor(boxed)[None], np.stack(maps).astype(np.float32)[None]


def squares_sample(rng, themes, n=32):
    img, (x0, y0, side), labels, _ = render(rng, themes)
    occ, emp = np.argwhere(labels > 0), np.argwhere(labels == 0)
    rng.shuffle(occ)
    rng.shuffle(emp)
    k = min(len(occ), 22)
    cells = np.concatenate([occ[:k], emp[:n - k], occ[k:]])[:n]
    x = to_tensor(square_crops(img, x0, y0, side, cells, jitter=rng))
    return x, labels[cells[:, 0], cells[:, 1]].astype(np.int64)


def orient_sample(rng, themes):
    img, (x0, y0, side), _, digits = render(rng, themes)
    j = side / 8 * .04
    crops = label_crops(img, x0 + rng.uniform(-j, j), y0 + rng.uniform(-j, j), side)
    return to_tensor(crops), np.array(digits, dtype=np.int64)


SAMPLERS = {"locator": locator_sample, "squares": squares_sample, "orient": orient_sample}
BOARDS_PER_BATCH = {"locator": 32, "squares": 8, "orient": 32}
