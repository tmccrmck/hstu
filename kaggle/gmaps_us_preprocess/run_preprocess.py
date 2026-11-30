"""Stage 1 Kaggle kernel: preprocess all 51 US states Google Maps data.

Streams and deletes each state's raw .json.gz in /tmp to stay well under
Kaggle's 20 GB output disk limit, writes GZIP-compressed 64-shard TFRecords,
3D unit-sphere KD-tree 64-NN geo neighbors, and GPU-accelerated MiniLM place
description embeddings into ``/kaggle/working/data/gmaps_us``.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
DATA_DIR = Path("/kaggle/working/data/gmaps_us")
CONFIG_PATH = "configs/gmaps_us.yaml"


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    run(["nvidia-smi"])
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"

    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.preprocess import main; main('{CONFIG_PATH}', '{DATA_DIR}')",
        ],
        cwd=REPO_DIR,
        env=env,
    )

    # Ensure no temporary cache directory remains inside /kaggle/working
    cache_dir = DATA_DIR / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    run(["du", "-sh", str(DATA_DIR)])
    print(f"\nStage 1 US preprocessing complete. Vocab size: {(DATA_DIR / 'vocab_size.txt').read_text().strip()}", flush=True)


if __name__ == "__main__":
    main()
