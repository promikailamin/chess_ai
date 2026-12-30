"""Kaggle GPU training runner for promikailamin/chess_ai.

Clones the repo, downloads any existing checkpoints from the GitHub release
(model-latest), resumes training on GPU, exports FP32/INT8 ONNX models,
evaluates them, and copies all checkpoints and models into /kaggle/working/.
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "promikailamin/chess_ai"
RELEASE_TAG = "model-latest"
SQUARES_STEPS = "12000"
LOCATOR_STEPS = "6000"
ORIENT_STEPS = "1500"
HOLDOUT = ""

WORK_DIR = Path("/kaggle/working")
REPO_DIR = Path("/kaggle/tmp/chess_ai")


def run(cmd, cwd=None, check=True):
    print(f"> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def copy_outputs(repo_dir):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in ("runs/*.pt", "models/*.onnx", "models/report.json"):
        for src in repo_dir.glob(pattern):
            dst = WORK_DIR / src.name
            shutil.copy2(src, dst)
            print(f"Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)


def download_release_checkpoints(repo_dir):
    runs_dir = repo_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.github.com/repos/{REPO}/releases/tags/{RELEASE_TAG}"
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"No existing release '{RELEASE_TAG}'; starting fresh.", flush=True)
            return
        raise
    for asset in data.get("assets", []):
        name = asset.get("name", "")
        if not name.endswith(".pt"):
            continue
        url = asset["browser_download_url"]
        dest = runs_dir / name
        print(f"Downloading checkpoint {name} from {RELEASE_TAG}...", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"Downloaded {name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    print("Python:", sys.version, flush=True)
    run(["nvidia-smi"], check=False)

    # Ensure fonts for synthetic coordinate rendering
    run(["apt-get", "update", "-qq"], check=False)
    run(["apt-get", "install", "-y", "-qq", "fonts-dejavu-core"], check=False)

    # Clone repository
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", str(REPO_DIR)])

    # Keep Kaggle's built-in CUDA PyTorch; only install missing export/inference deps
    run([sys.executable, "-m", "pip", "install", "-q", "onnx==1.18.0", "onnxruntime==1.22.1", "pillow==11.3.0"])

    # Pull latest checkpoints from GitHub release so GPU & CPU runs stay synced
    download_release_checkpoints(REPO_DIR)

    # Train each stage on GPU with --resume, saving checkpoints to /kaggle/working/ after each stage
    stages = [
        ("squares", SQUARES_STEPS, "120"),
        ("locator", LOCATOR_STEPS, "90"),
        ("orient", ORIENT_STEPS, "15"),
    ]
    for task, steps, max_min in stages:
        cmd = [
            sys.executable, "-m", "chessvision.train",
            "--task", task,
            "--steps", str(steps),
            "--max-minutes", max_min,
            "--holdout", HOLDOUT,
            "--resume",
        ]
        run(cmd, cwd=REPO_DIR)
        copy_outputs(REPO_DIR)

    # Export ONNX FP32 + INT8
    run([sys.executable, "-m", "chessvision.export", "--holdout", HOLDOUT], cwd=REPO_DIR)
    copy_outputs(REPO_DIR)

    # Evaluate (non-fatal so checkpoints and models are still uploaded even if below target)
    res = run([sys.executable, "-m", "chessvision.evaluate", "--holdout", HOLDOUT], cwd=REPO_DIR, check=False)
    copy_outputs(REPO_DIR)
    if res.returncode != 0:
        print(f"WARNING: evaluate exited with code {res.returncode} (models & checkpoints still saved).", flush=True)


if __name__ == "__main__":
    main()
