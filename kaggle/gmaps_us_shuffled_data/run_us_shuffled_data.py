"""Kaggle CPU kernel: rebuild 51-state US TFRecords with users uniformly shuffled across all 51 states.

Fixes the state-ordered (AL -> WY) user layout inside train/val/test TFRecords while keeping
``train_windows: 1`` (matches tpu-v5) and storing ``old_ids`` (``history_profile_len: 150``)
so future profile runs can mount this exact dataset without re-preprocessing.
Reuses all 2,879,835 MiniLM embeddings, metadata, and KD-tree from ``hstu-rec-gmaps-us-preprocess``
on CPU (0 GPU/TPU quota).
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT = Path("/kaggle/working/data/gmaps_us_shuffled")


def run(cmd, cwd=None, env=None):
    print(f">>> {' '.join(cmd)[:220]}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main():
    run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)
    reuse = next(Path("/kaggle/input").rglob("vocab_size.txt")).parent
    print(f"Reusing 51-state US metadata from {reuse}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"
    run(
        [
            sys.executable, "-m", "hstu_rec.preprocess.rewrite_sequences",
            "configs/gmaps_us_shuffled.yaml", str(OUT), str(reuse),
        ],
        cwd=REPO_DIR,
        env=env,
    )
    run(["du", "-sh", str(OUT)])


if __name__ == "__main__":
    main()
