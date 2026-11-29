"""Stage 2 Kaggle TPU kernel: train + evaluate HSTU on pre-mounted Google Maps NY data.

Uses Kaggle's 8-core TPU VM (native JAX + mixed_bfloat16 + Keras DataParallel)
reading preprocessed artifacts from ``trentmccormick/hstu-rec-gmaps-ny-preprocess``.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
MOUNTED_DATA_DIR = Path("/kaggle/input/hstu-rec-gmaps-ny-preprocess/data/gmaps_ny")
OUT_DIR = Path("/kaggle/working")
CONFIG_PATH = "configs/gmaps_ny.yaml"


def run(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict | None = None) -> int:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def main() -> None:
    run([sys.executable, "-c", "import jax; print('JAX devices:', jax.devices())"], check=False)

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

    # Switch mixed_float16 -> mixed_bfloat16 for TPU native precision
    tpu_cfg = Path("/tmp/gmaps_ny_tpu.yaml")
    cfg_text = (REPO_DIR / CONFIG_PATH).read_text()
    cfg_text = cfg_text.replace("mixed_float16", "mixed_bfloat16")
    tpu_cfg.write_text(cfg_text)

    if not MOUNTED_DATA_DIR.exists():
        raise FileNotFoundError(f"Expected pre-mounted Stage 1 data at {MOUNTED_DATA_DIR}")
    print(f"Using pre-mounted data: {MOUNTED_DATA_DIR}", flush=True)

    # Train across all 8 TPU cores via Keras DataParallel
    run(
        [sys.executable, "-c", f"from hstu_rec.train import main; main('{tpu_cfg}', '{MOUNTED_DATA_DIR}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Full-catalogue evaluation
    weights_path = REPO_DIR / "runs" / "gmaps_ny" / "model.weights.h5"
    run(
        [sys.executable, "-c", f"from hstu_rec.evaluate import main; main('{tpu_cfg}', '{MOUNTED_DATA_DIR}', '{weights_path}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Sample NY recommendations
    run(
        [
            sys.executable, "-c",
            "import pandas as pd; from hstu_rec.recommend import main; "
            f"tdf = pd.read_parquet('{MOUNTED_DATA_DIR}/item_titles.parquet'); "
            "sample = tdf[tdf['title'].str.contains('restaurant|Coffee', case=False, na=False)].head(3); "
            "print('Input history:'); "
            "[print('  -', r.title) for r in sample.itertuples()]; "
            f"main('{tpu_cfg}', '{MOUNTED_DATA_DIR}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
        ],
        cwd=REPO_DIR,
        check=False,
        env=env,
    )

    if weights_path.exists():
        shutil.copy2(weights_path, OUT_DIR / "gmaps_ny_tpu_model.weights.h5")


if __name__ == "__main__":
    main()
