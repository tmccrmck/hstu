"""Kaggle CPU kernel: build NY multi-window training data (Track B-a), reusing metadata.

Re-ingests NY reviews and rewrites only the sequence TFRecords with ``train_windows: 8``,
copying metadata / MiniLM embeddings / geo neighbors from ``hstu-rec-gmaps-ny-preprocess``.
CPU-only, so no GPU/TPU quota.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT = Path("/kaggle/working/data/gmaps_ny_windows")


def run(cmd, cwd=None, env=None):
    print(f">>> {' '.join(cmd)[:200]}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main():
    run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)
    reuse = next(Path("/kaggle/input").rglob("vocab_size.txt")).parent
    print(f"Reusing metadata from {reuse}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"
    run([sys.executable, "-m", "hstu_rec.preprocess.rewrite_sequences",
         "configs/gmaps_ny_windows.yaml", str(OUT), str(reuse)], cwd=REPO_DIR, env=env)
    run(["du", "-sh", str(OUT)])


if __name__ == "__main__":
    main()
