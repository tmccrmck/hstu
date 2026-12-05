"""Kaggle CPU kernel: build 51-state US multi-window + old_ids data (Track B-a/B-c).

Re-ingests all 51 US states (stream-and-delete in /tmp) and rewrites only the 64-shard
GZIP TFRecords with ``train_windows: 8`` (recovers ~24.5% / ~85M dropped US visits) and
``history_profile_len: 150`` (L=50+150=200 -> 99.0% of US users untruncated), aligning
all surviving POIs to ``hstu-rec-gmaps-us-preprocess``'s exact 2,879,835-item map so
all MiniLM embeddings, metadata, and KD-tree neighbors are reused on CPU (0 GPU/TPU quota).
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT = Path("/kaggle/working/data/gmaps_us_windows")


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
            "configs/gmaps_us_windows.yaml", str(OUT), str(reuse),
        ],
        cwd=REPO_DIR,
        env=env,
    )
    run(["du", "-sh", str(OUT)])


if __name__ == "__main__":
    main()
