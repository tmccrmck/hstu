"""Quick 7-minute seen-item pollution check on our saved 51-state US v9 checkpoint (1x T4)."""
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
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"

    data_dir = find_single("vocab_size.txt").parent
    weights_path = find_single("model.weights.h5")
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.evaluate import main; "
            f"main('{CONFIG_PATH}', '{data_dir}', '{weights_path}', max_eval_users=32000)",
        ],
        cwd=REPO_DIR,
        env=env,
    )


if __name__ == "__main__":
    main()
