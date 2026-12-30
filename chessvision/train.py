"""python -m chessvision.train --task squares --steps 12000 --max-minutes 140"""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .data import BOARDS_PER_BATCH, SAMPLERS
from .models import NETS
from .synth import Themes


class Stream(IterableDataset):
    def __init__(self, task, holdout, seed):
        self.task, self.holdout, self.seed = task, holdout, seed

    def __iter__(self):
        wid = get_worker_info().id if get_worker_info() else 0
        rng = np.random.default_rng(self.seed + wid)
        themes = Themes(self.holdout)
        while True:
            x, y = SAMPLERS[self.task](rng, themes)
            yield torch.from_numpy(x), torch.from_numpy(y)


def collate(items):
    return torch.cat([i[0] for i in items]), torch.cat([i[1] for i in items])


def loss_fn(task, out, y):
    if task == "locator":                      # cross-entropy over heatmap positions
        return -(y.flatten(2) * out.flatten(2).log_softmax(-1)).sum(-1).mean()
    return torch.nn.functional.cross_entropy(out, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(NETS), required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--holdout", default="", help="comma-separated themes never trained on")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", action="store_true", help="resume weights from {out}/{task}.pt if present")
    a = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cpus = os.cpu_count() or 2
    holdout = [h for h in a.holdout.split(",") if h]
    loader = DataLoader(Stream(a.task, holdout, 1000), batch_size=BOARDS_PER_BATCH[a.task],
                        collate_fn=collate, num_workers=max(1, cpus - 1), persistent_workers=True)
    net = NETS[a.task][0]().to(dev)
    Path(a.out).mkdir(exist_ok=True)
    ckpt = Path(a.out) / f"{a.task}.pt"
    if a.resume and ckpt.is_file():
        net.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        print(f"Resumed {a.task} weights from {ckpt}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.02)

    start, running = time.time(), []
    for step, (x, y) in enumerate(loader, 1):
        # LR follows whichever runs out first (steps or time), so it always anneals fully.
        prog = min(1.0, max(step / a.steps, (time.time() - start) / (a.max_minutes * 60)))
        warm = min(1.0, step / 200)
        for g in opt.param_groups:
            g["lr"] = a.lr * warm * (.02 + .98 * .5 * (1 + math.cos(math.pi * prog)))
        loss = loss_fn(a.task, net(x.to(dev)), y.to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        running.append(loss.item())
        if step % 100 == 0 or prog >= 1:
            print(f"{a.task} step {step}/{a.steps} loss {np.mean(running):.4f} "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
            running = []
            torch.save(net.state_dict(), ckpt)
        if prog >= 1:
            break


if __name__ == "__main__":
    main()
