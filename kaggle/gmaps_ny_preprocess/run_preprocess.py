"""Stage 1 Kaggle kernel: preprocess Google Maps NY once and save to /kaggle/working/data/gmaps_ny.

Mount this kernel's output in ``kaggle/gmaps_ny_train`` so training experiments
skip the ~10 min download + TFRecord + MiniLM encoding step completely.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
DATA_DIR = Path("/kaggle/working/data/gmaps_ny")
CONFIG_PATH = "configs/gmaps_ny.yaml"


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    if not REPO_DIR.exists():
        run(["git", "clone", "--recurse-submodules", "-b", "refactor/gmaps-scale", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/vendor/RecML:{REPO_DIR}/src"

    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.preprocess import main; main('{CONFIG_PATH}', '{DATA_DIR}')",
        ],
        cwd=REPO_DIR,
        env=env,
    )

    # Remove raw .json.gz cache so Kaggle only persists the compact preprocessed artifacts
    cache_dir = DATA_DIR / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    vocab_size = (DATA_DIR / "vocab_size.txt").read_text().strip()
    print(f"\nPreprocessed NY ready in {DATA_DIR} (vocab_size={vocab_size})", flush=True)


if __name__ == "__main__":
    main()
