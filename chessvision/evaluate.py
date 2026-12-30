"""End-to-end accuracy (screenshot in, 64 squares out) for FP32 and INT8."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .infer import Predictor
from .synth import Themes, render


def placement_grid(fen):
    rows = []
    for row in fen.split()[0].split("/"):
        cells = []
        for ch in row:
            cells += [""] * int(ch) if ch.isdigit() else [ch]
        rows.append(cells)
    return np.array(rows)


def synthetic(pred, themes, n, seed=12345):
    rng = np.random.default_rng(seed)
    squares = boards = located = 0
    for _ in range(n):
        img, (x0, y0, side), labels, _ = render(rng, themes)
        res = pred.predict(img, orientation="white")       # compare in image order
        ok = res["grid"] == labels
        squares += ok.sum()
        boards += ok.all()
        x, y, s = res["box"]
        located += max(abs(x - x0), abs(y - y0), abs(s - side)) < side / 8 * .15
    return {"square_acc": squares / (64 * n), "board_exact": boards / n, "board_located": located / n}


def real(pred, folder):
    out = {}
    for f in sorted(Path(folder).glob("*.fen")):
        img = next((f.with_suffix(e) for e in (".png", ".jpg", ".jpeg", ".webp")
                    if f.with_suffix(e).exists()), None)
        if img:
            got = placement_grid(pred.predict(Image.open(img))["fen"])
            out[img.name] = float((got == placement_grid(f.read_text())).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--holdout", default="")
    ap.add_argument("--min-square-acc", type=float, default=.999)
    ap.add_argument("--min-board-exact", type=float, default=.95)
    a = ap.parse_args()
    themes = Themes()
    holdout = [h for h in a.holdout.split(",") if h]
    sets = [h for h in holdout if (Path(__file__).parent.parent / "assets/pieces" / h).is_dir()]
    report = {}
    for prec in ("fp32", "int8"):
        pred = Predictor(a.models, prec)
        report[prec] = {"synthetic": synthetic(pred, themes, a.n), "real": real(pred, "real_tests")}
        if sets:
            report[prec]["unseen_piece_sets"] = synthetic(pred, Themes(only=sets), a.n // 4)
    text = json.dumps(report, indent=2, default=float)
    print(text)
    Path(a.models, "report.json").write_text(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(f"## Accuracy\n```json\n{text}\n```\n")
    s = report["int8"]["synthetic"]
    if s["square_acc"] < a.min_square_acc or s["board_exact"] < a.min_board_exact:
        sys.exit("INT8 accuracy is below the target; see report above")


if __name__ == "__main__":
    main()
