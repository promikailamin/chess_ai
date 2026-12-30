"""Screenshot -> piece positions (ONNX Runtime; no PyTorch needed)."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .common import CLASSES, FEN_CHARS, HEAT, label_crops, letterbox, square_crops, to_tensor


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _peak(logits):
    """Sub-pixel peak of one heatmap, in locator input pixels."""
    p = _softmax(logits.reshape(-1)).reshape(HEAT, HEAT)
    py, px = np.unravel_index(p.argmax(), p.shape)
    ys = np.arange(max(0, py - 2), min(HEAT, py + 3))
    xs = np.arange(max(0, px - 2), min(HEAT, px + 3))
    w = p[np.ix_(ys, xs)]
    return (((w.sum(0) * xs).sum() / w.sum() + .5) * 4,
            ((w.sum(1) * ys).sum() / w.sum() + .5) * 4)


def refine_grid(img, x0, y0, side):
    """Snap the CNN estimate to the 9x9 grid lines using image gradients."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape
    xa, xb = max(0, int(x0)), min(w, int(x0 + side))
    ya, yb = max(0, int(y0)), min(h, int(y0 + side))
    if xb - xa < 64 or yb - ya < 64:
        return x0, y0, side

    def profile(a, axis):
        p = np.median(np.abs(np.diff(a, axis=axis)), axis=1 - axis)
        p = np.concatenate([[0], p, [0]])            # index = pixel boundary
        return np.maximum(p, .7 * np.maximum(np.roll(p, 1), np.roll(p, -1)))

    px, py = profile(g[ya:yb, :], 1), profile(g[:, xa:xb], 0)
    s0 = side / 8
    offs = np.arange(-.2 * s0, .2 * s0 + .01, .5)

    def best(p, start, s):
        pos = start + offs[:, None] + s * np.arange(1, 8)
        score = np.interp(pos, np.arange(len(p)), p).sum(1) - np.abs(offs) / s0
        i = score.argmax()
        return score[i], start + offs[i]

    top = None
    for s in np.linspace(.96 * s0, 1.04 * s0, 33):
        sx, bx = best(px, x0 + 4 * (s0 - s), s)
        sy, by = best(py, y0 + 4 * (s0 - s), s)
        score = sx + sy - 20 * abs(s - s0) / s0
        if top is None or score > top[0]:
            top = (score, bx, by, 8 * s)
    return top[1:]


class Predictor:
    def __init__(self, model_dir="models", precision="int8"):
        opt = ort.SessionOptions()
        self.net = {t: ort.InferenceSession(str(Path(model_dir) / f"{t}.{precision}.onnx"), opt,
                                            providers=["CPUExecutionProvider"])
                    for t in ("locator", "squares", "orient")}

    def _run(self, task, x):
        return self.net[task].run(None, {"input": x})[0]

    def _locate_once(self, img):
        boxed, k, dx, dy = letterbox(img)
        heat = self._run("locator", to_tensor(boxed)[None])[0]
        (ax, ay), (bx, by) = _peak(heat[0]), _peak(heat[1])
        side = max(8.0, ((bx - ax) + (by - ay)) / 2 / k)
        cx, cy = ((ax + bx) / 2 - dx) / k, ((ay + by) / 2 - dy) / k
        return cx - side / 2, cy - side / 2, side

    def locate(self, img):
        x0, y0, side = self._locate_once(img)
        m = side * .1                                  # second, zoomed-in pass
        l, t = max(0, int(x0 - m)), max(0, int(y0 - m))
        r, b = min(img.width, int(x0 + side + m)), min(img.height, int(y0 + side + m))
        if r - l > 32 and b - t > 32:
            x, y, side = self._locate_once(img.crop((l, t, r, b)))
            x0, y0 = x + l, y + t
        x0, y0, side = refine_grid(img, x0, y0, side)
        side = min(side, img.width, img.height)        # keep the box inside the image
        return (min(max(x0, 0), img.width - side), min(max(y0, 0), img.height - side), side)

    def _flipped(self, img, box, grid):
        """True if black is at the bottom. Reads rank digits, else guesses from the pieces."""
        p = _softmax(self._run("orient", to_tensor(label_crops(img, *box))))
        white = np.log(p[0, 1] + 1e-6) + np.log(p[1, 0] + 1e-6)    # top '8', bottom '1'
        black = np.log(p[0, 0] + 1e-6) + np.log(p[1, 1] + 1e-6)
        if max(p[0, :2].max(), p[1, :2].max()) > .8 and abs(white - black) > 1:
            return bool(black > white), "coordinates"
        rows = np.arange(8)[:, None].repeat(8, 1)
        w, b = (grid >= 1) & (grid <= 6), grid >= 7
        if w.any() and b.any():
            return bool(rows[w].mean() < rows[b].mean()), "guess"
        return False, "guess"

    def predict(self, image, orientation="auto"):
        img = image if isinstance(image, Image.Image) else Image.open(image)
        img = img.convert("RGB")
        box = self.locate(img)
        cells = [(r, c) for r in range(8) for c in range(8)]
        probs = _softmax(self._run("squares", to_tensor(square_crops(img, *box, cells))))
        grid = probs.argmax(1).reshape(8, 8)
        conf = float(probs.max(1).min())
        if orientation == "auto":
            flipped, source = self._flipped(img, box, grid)
        else:
            flipped, source = orientation == "black", "user"
        view = grid[::-1, ::-1] if flipped else grid
        pieces = {f"{'abcdefgh'[c]}{8 - r}": CLASSES[view[r, c]]
                  for r in range(8) for c in range(8) if view[r, c]}
        rows = []
        for r in range(8):
            row, gap = "", 0
            for v in view[r]:
                if v:
                    row += (str(gap) if gap else "") + FEN_CHARS[v]
                    gap = 0
                else:
                    gap += 1
            rows.append(row + (str(gap) if gap else ""))
        return {"pieces": pieces, "fen": "/".join(rows), "grid": grid, "box": box,
                "flipped": flipped, "orientation_source": source, "min_confidence": conf}
