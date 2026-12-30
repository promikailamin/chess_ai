"""Generate 30 synthetic chess PNGs (15 3D + 15 2D) with random FENs and benchmark FP32 & INT8 ONNX models."""
import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from chessvision.common import FEN_CHARS, label_crops, letterbox, square_crops, to_tensor
from chessvision.infer import Predictor, _peak, _softmax, refine_grid
from chessvision.synth import ASSETS, Themes, random_position, render

SETS_3D = ["3d_chesskid", "3d_plastic", "3d_staunton", "3d_wood"]
SETS_2D = [
    "alpha", "classic", "club", "condal", "glass",
    "gothic", "icy_sea", "marble", "metal", "modern",
    "neo_wood", "neon", "newspaper", "tournament", "wood",
]


def grid_to_fen(grid):
    rows = []
    for r in range(8):
        row, gap = "", 0
        for v in grid[r]:
            v = int(v)
            if v:
                row += (str(gap) if gap else "") + FEN_CHARS[v]
                gap = 0
            else:
                gap += 1
        rows.append(row + (str(gap) if gap else ""))
    return "/".join(rows)


def timed_predict(pred, png_path):
    t0 = time.perf_counter()
    img = Image.open(png_path).convert("RGB")
    t1 = time.perf_counter()

    # Locate (two-pass CNN + grid refinement)
    x0, y0, side = pred._locate_once(img)
    m = side * 0.1
    l, t = max(0, int(x0 - m)), max(0, int(y0 - m))
    r, b = min(img.width, int(x0 + side + m)), min(img.height, int(y0 + side + m))
    if r - l > 32 and b - t > 32:
        x, y, side = pred._locate_once(img.crop((l, t, r, b)))
        x0, y0 = x + l, y + t
    x0, y0, side = refine_grid(img, x0, y0, side)
    side = min(side, img.width, img.height)
    box = (min(max(x0, 0), img.width - side), min(max(y0, 0), img.height - side), side)
    t2 = time.perf_counter()

    # Square crop + tensor prep
    cells = [(rr, cc) for rr in range(8) for cc in range(8)]
    sq_tensor = to_tensor(square_crops(img, *box, cells))
    t3 = time.perf_counter()

    # Square CNN inference
    probs = _softmax(pred._run("squares", sq_tensor))
    grid = probs.argmax(1).reshape(8, 8)
    conf = float(probs.max(1).min())
    t4 = time.perf_counter()

    # Orientation inference
    flipped, source = pred._flipped(img, box, grid)
    t5 = time.perf_counter()

    view = grid[::-1, ::-1] if flipped else grid
    fen_auto = grid_to_fen(view)
    fen_white = grid_to_fen(grid)

    return {
        "grid": grid,
        "box": box,
        "flipped": flipped,
        "orientation_source": source,
        "fen_auto": fen_auto,
        "fen_white": fen_white,
        "min_confidence": conf,
        "timings_ms": {
            "load_ms": (t1 - t0) * 1000.0,
            "locate_ms": (t2 - t1) * 1000.0,
            "crop_ms": (t3 - t2) * 1000.0,
            "squares_ms": (t4 - t3) * 1000.0,
            "orient_ms": (t5 - t4) * 1000.0,
            "total_ms": (t5 - t0) * 1000.0,
        },
    }


def summarize_times(rows):
    keys = ["load_ms", "locate_ms", "crop_ms", "squares_ms", "orient_ms", "total_ms"]
    out = {}
    for k in keys:
        vals = sorted(r["timings_ms"][k] for r in rows)
        n = len(vals)
        out[k] = {
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "p95": round(vals[min(n - 1, int(0.95 * n))], 2),
            "min": round(vals[0], 2),
            "max": round(vals[-1], 2),
        }
    return out


def summarize_acc(rows):
    n = len(rows)
    sq_ok = sum(r["square_correct"] for r in rows)
    return {
        "count": n,
        "squares_total": n * 64,
        "squares_correct": sq_ok,
        "square_acc": round(sq_ok / (n * 64), 6),
        "board_exact_image_order": sum(1 for r in rows if r["board_exact_image_order"]),
        "board_exact_image_order_rate": round(sum(1 for r in rows if r["board_exact_image_order"]) / n, 4),
        "board_exact_auto_fen": sum(1 for r in rows if r["board_exact_auto_fen"]),
        "board_exact_auto_fen_rate": round(sum(1 for r in rows if r["board_exact_auto_fen"]) / n, 4),
        "board_located": sum(1 for r in rows if r["board_located"]),
        "board_located_rate": round(sum(1 for r in rows if r["board_located"]) / n, 4),
        "orientation_ok": sum(1 for r in rows if r["orientation_ok"]),
        "orientation_ok_rate": round(sum(1 for r in rows if r["orientation_ok"]) / n, 4),
        "mean_box_error_px": round(statistics.mean(r["box_error_px"] for r in rows), 2),
        "min_confidence": round(min(r["min_confidence"] for r in rows), 4),
        "mean_min_confidence": round(statistics.mean(r["min_confidence"] for r in rows), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    out_dir = Path(a.out)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(a.seed)
    all_sets = sorted(os.listdir(ASSETS / "pieces"))
    available_3d = [s for s in SETS_3D if s in all_sets]
    available_2d = [s for s in SETS_2D if s in all_sets]
    if len(available_3d) == 0:
        raise RuntimeError("No 3D piece sets found in assets/pieces")

    # Build 30 test specifications: 15 3D + 15 2D
    specs = []
    for i in range(15):
        specs.append(("3D", available_3d[i % len(available_3d)], i + 1))
    for i in range(15):
        specs.append(("2D", available_2d[i % len(available_2d)], i + 1))

    # Cache Themes objects per piece set so board PNGs load once
    board_themes = Themes(only=[available_3d[0]])
    items = []
    for idx, (style, pset_name, local_i) in enumerate(specs, 1):
        t_obj = Themes(only=[pset_name])
        t_obj.boards = board_themes.boards
        labels = random_position(rng)
        flipped = bool(rng.random() < 0.5)
        img, (x0, y0, side), labels, digits = render(rng, t_obj, labels=labels, flipped=flipped, degrade=True)
        true_view = labels[::-1, ::-1] if flipped else labels
        true_fen = grid_to_fen(true_view)
        true_img_fen = grid_to_fen(labels)

        fname = f"{idx:02d}_{style.lower()}_{pset_name}.png"
        fpath = img_dir / fname
        img.save(fpath, "PNG")
        (img_dir / fname).with_suffix(".fen").write_text(true_fen + "\n")

        items.append({
            "id": idx,
            "file": fname,
            "style": style,
            "piece_set": pset_name,
            "img_w": img.width,
            "img_h": img.height,
            "true_box": [round(float(x0), 2), round(float(y0), 2), round(float(side), 2)],
            "true_flipped": flipped,
            "has_coordinates": digits != [2, 2],
            "true_fen": true_fen,
            "true_img_fen": true_img_fen,
            "labels": labels,
            "path": fpath,
        })

    print(f"Generated {len(items)} PNGs (15 3D + 15 2D) in {img_dir}", flush=True)

    # Benchmark FP32 and INT8
    model_sizes = {}
    for prec in ("fp32", "int8"):
        model_sizes[prec] = {
            t: Path(a.models, f"{t}.{prec}.onnx").stat().st_size
            for t in ("locator", "squares", "orient")
        }

    results = {}
    for prec in ("fp32", "int8"):
        pred = Predictor(a.models, prec)
        # Warm-up (not timed)
        _ = timed_predict(pred, items[0]["path"])

        rows = []
        for it in items:
            res = timed_predict(pred, it["path"])
            ok = res["grid"] == it["labels"]
            sq_correct = int(ok.sum())
            bx, by, bs = res["box"]
            x0, y0, side = it["true_box"]
            box_err = max(abs(bx - x0), abs(by - y0), abs(bs - side))
            located = bool(box_err < side / 8 * 0.15)
            orient_ok = bool(res["flipped"] == it["true_flipped"])
            exact_img = bool(ok.all())
            exact_auto = bool(res["fen_auto"] == it["true_fen"])

            rows.append({
                "id": it["id"],
                "file": it["file"],
                "style": it["style"],
                "piece_set": it["piece_set"],
                "img_size": f"{it['img_w']}x{it['img_h']}",
                "has_coordinates": it["has_coordinates"],
                "true_flipped": it["true_flipped"],
                "pred_flipped": res["flipped"],
                "orientation_source": res["orientation_source"],
                "orientation_ok": orient_ok,
                "true_fen": it["true_fen"],
                "pred_fen": res["fen_auto"],
                "square_correct": sq_correct,
                "square_acc": round(sq_correct / 64.0, 4),
                "board_exact_image_order": exact_img,
                "board_exact_auto_fen": exact_auto,
                "board_located": located,
                "box_error_px": round(float(box_err), 2),
                "min_confidence": round(res["min_confidence"], 4),
                "timings_ms": {k: round(v, 2) for k, v in res["timings_ms"].items()},
            })

        rows_3d = [r for r in rows if r["style"] == "3D"]
        rows_2d = [r for r in rows if r["style"] == "2D"]
        results[prec] = {
            "overall": {"accuracy": summarize_acc(rows), "latency_ms": summarize_times(rows)},
            "3d": {"accuracy": summarize_acc(rows_3d), "latency_ms": summarize_times(rows_3d)},
            "2d": {"accuracy": summarize_acc(rows_2d), "latency_ms": summarize_times(rows_2d)},
            "images": rows,
        }

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": a.seed,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor() or "x86_64",
            "onnxruntime": ort.__version__,
            "providers": ["CPUExecutionProvider"],
        },
        "model_sizes_bytes": model_sizes,
        "sets_3d_used": available_3d,
        "sets_2d_used": available_2d,
        "results": results,
    }

    report_path = out_dir / "benchmark_30.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {report_path} ({report_path.stat().st_size} bytes)", flush=True)
    for prec in ("fp32", "int8"):
        ov = results[prec]["overall"]
        print(
            f"{prec.upper()}: sq={ov['accuracy']['square_acc']*100:.2f}% "
            f"exact_img={ov['accuracy']['board_exact_image_order']}/30 "
            f"exact_auto={ov['accuracy']['board_exact_auto_fen']}/30 "
            f"mean={ov['latency_ms']['total_ms']['mean']:.2f}ms "
            f"median={ov['latency_ms']['total_ms']['median']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
