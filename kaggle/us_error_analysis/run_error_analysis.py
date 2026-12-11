"""Error analysis on the 51-state US v9 checkpoint (val 32k + test 250k, 1x T4 GPU).

Evaluates both val (32,000 users) and test (250,000 users) through the exact same
chunked precomputed-table scorer (0 KB MLIR capture), diagnoses:
  - Val vs. test distribution & recall gap (HR@10/50/100/500/1000, MRR, median rank)
  - Right-region vs. wrong-region misses (distance buckets, L1 cluster match, category match)
  - Logit-component attribution on misses (cosine vs. item_bias vs. cand_dist_bias)
  - Persists per_user_val.npz and per_user_test.npz for paired significance testing
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT_DIR = Path("/kaggle/working/error_analysis")
CONFIG_PATH = "configs/gmaps_us_emb_profile_gpu.yaml"


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def find_single(pattern: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} under /kaggle/input")
    return matches[0]


def main() -> None:
    subprocess.run(["nvidia-smi"])
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"

    data_dir = find_single("vocab_size.txt").parent
    weights_path = find_single("model.weights.h5")
    print(f"Data dir    : {data_dir}", flush=True)
    print(f"Weights path: {weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    run(
        [
            sys.executable, "-m", "hstu_rec.error_analysis",
            "--config", CONFIG_PATH,
            "--data", str(data_dir),
            "--model", str(weights_path),
            "--out", str(OUT_DIR),
            "--max-val-users", "32000",
            "--max-test-users", "50000",
            "--exclude-seen",
        ],
        cwd=REPO_DIR,
        env=env,
    )


if __name__ == "__main__":
    main()
