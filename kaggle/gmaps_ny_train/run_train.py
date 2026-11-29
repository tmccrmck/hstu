"""Stage 2 Kaggle kernel: train + evaluate HSTU on pre-mounted Google Maps NY data.

Reads preprocessed TFRecords + metadata + MiniLM embeddings directly from
``/kaggle/input/hstu-rec-gmaps-ny-preprocess/data/gmaps_ny`` (0s preprocess)
and automatically trains across both Kaggle T4 GPUs via Keras DataParallel.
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
MOUNTED_DATA_DIR = Path("/kaggle/input/hstu-rec-gmaps-ny-preprocess/data/gmaps_ny")
FALLBACK_DATA_DIR = Path("/tmp/data/gmaps_ny")
OUT_DIR = Path("/kaggle/working")
CONFIG_PATH = "configs/gmaps_ny.yaml"
RUN_TESTS = os.environ.get("RUN_TESTS", "0") == "1"


def run(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict | None = None) -> int:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def main() -> None:
    run(["nvidia-smi"], check=False)

    check_jax = subprocess.run(
        [sys.executable, "-c", "import jax; devs = jax.devices(); print('JAX devices:', devs); assert any(d.platform == 'gpu' for d in devs)"],
    )
    if check_jax.returncode != 0:
        run([sys.executable, "-m", "pip", "install", "-q", "jax[cuda12]"])

    if not REPO_DIR.exists():
        run(["git", "clone", "--recurse-submodules", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    run([
        sys.executable, "-m", "pip", "install", "-q",
        "fiddle", "clu", "chex", "einops", "jaxtyping",
        "keras-hub", "orbax-checkpoint", "optax", "flax",
    ])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/vendor/RecML:{REPO_DIR}/src"

    if RUN_TESTS:
        run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-timeout"])
        run([sys.executable, "-m", "pytest", "-q", "-m", ""], cwd=REPO_DIR, env=env)

    matches = list(Path("/kaggle/input").rglob("vocab_size.txt"))
    if matches:
        data_dir = matches[0].parent
        print(f"Using pre-mounted data: {data_dir}", flush=True)
    else:
        data_dir = FALLBACK_DATA_DIR
        print(f"Mounted data not found; running preprocess into {data_dir}...", flush=True)
        run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"])
        run(
            [sys.executable, "-c", f"from hstu_rec.preprocess import main; main('{CONFIG_PATH}', '{data_dir}')"],
            cwd=REPO_DIR,
            env=env,
        )

    # Train (auto-uses DataParallel across both Kaggle T4 GPUs)
    run(
        [sys.executable, "-c", f"from hstu_rec.train import main; main('{CONFIG_PATH}', '{data_dir}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Full-catalogue evaluation
    weights_path = REPO_DIR / "runs" / "gmaps_ny" / "model.weights.h5"
    run(
        [sys.executable, "-c", f"from hstu_rec.evaluate import main; main('{CONFIG_PATH}', '{data_dir}', '{weights_path}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Sample recommendations
    run(
        [
            sys.executable, "-c",
            "import pandas as pd; from hstu_rec.recommend import main; "
            f"tdf = pd.read_parquet('{data_dir}/item_titles.parquet'); "
            "sample = tdf[tdf['title'].str.contains('restaurant|Coffee', case=False, na=False)].head(3); "
            "print('Input history:'); "
            "[print('  -', r.title) for r in sample.itertuples()]; "
            f"main('{CONFIG_PATH}', '{data_dir}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
        ],
        cwd=REPO_DIR,
        check=False,
        env=env,
    )

    if weights_path.exists():
        shutil.copy2(weights_path, OUT_DIR / "gmaps_ny_model.weights.h5")


if __name__ == "__main__":
    main()
