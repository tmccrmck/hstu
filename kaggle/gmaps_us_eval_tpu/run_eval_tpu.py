"""Eval-only Kaggle TPU kernel for the trained 51-state US HSTU model (2.88M POIs).

Mounts preprocessed data from ``trentmccormick/hstu-rec-gmaps-us-preprocess`` and
the trained Epoch 9 checkpoint from ``trentmccormick/hstu-rec-gmaps-us-train-tpu-v4``,
then runs full-2.88M-POI test evaluation (50,000 US users) across all 8 TPU v5e cores
using Keras 3 ModelParallel plus nationwide sample recommendations.
"""
import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
CONFIG_PATH = "configs/gmaps_us.yaml"


def run(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict | None = None) -> int:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def find_input(filename: str) -> Path:
    matches = list(Path("/kaggle/input").rglob(filename))
    if not matches:
        print("Contents of /kaggle/input:", list(Path("/kaggle/input").rglob("*"))[:40], flush=True)
        raise FileNotFoundError(f"Could not find {filename} under /kaggle/input")
    return matches[0]


def main() -> None:
    check_tpu = subprocess.run(
        [sys.executable, "-c", "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'tpu' and len(devs) >= 8"],
    )
    if check_tpu.returncode != 0:
        raise RuntimeError("Expected 8 TPU v5e cores")

    check_tf = subprocess.run(
        [sys.executable, "-c", "import tensorflow as tf; print('TF:', tf.__version__)"],
    )
    if check_tf.returncode != 0:
        print("Reinstalling tensorflow-cpu...", flush=True)
        run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "tensorflow", "tensorflow-cpu", "tensorflow-tpu"],
            check=False,
        )
        for sp in site.getsitepackages():
            leftover = Path(sp) / "tensorflow"
            if leftover.exists():
                shutil.rmtree(leftover, ignore_errors=True)
        run([sys.executable, "-m", "pip", "install", "-q", "tensorflow-cpu"])
        run([
            sys.executable, "-c",
            "import tensorflow as tf, keras, jax; "
            "devs = jax.devices(); "
            "print('Post-fix TF:', tf.__version__, 'Keras:', keras.__version__, 'JAX:', devs); "
            "assert jax.default_backend() == 'tpu' and len(devs) >= 8",
        ])

    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"

    data_dir = find_input("vocab_size.txt").parent
    weights_url = os.environ.get("WEIGHTS_URL", "")
    try:
        weights_path = find_input("model.weights.h5")
    except FileNotFoundError:
        if not weights_url:
            raise
        weights_path = Path("/tmp/model.weights.h5")
        run([
            "curl", "--http1.1", "--retry", "5", "--retry-delay", "2", "--retry-all-errors",
            "-C", "-", "-fSL", "-o", str(weights_path), weights_url,
        ])
    print(f"Data dir    : {data_dir}", flush=True)
    print(f"Weights path: {weights_path} ({weights_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    # Full-2.88M-POI catalogue evaluation over 50,000 US test users across 8 TPU v5e cores
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.evaluate import main; main('{CONFIG_PATH}', '{data_dir}', '{weights_path}', max_eval_users=50000)",
        ],
        cwd=REPO_DIR,
        env=env,
    )

    # Sample nationwide recommendations
    run(
        [
            sys.executable, "-c",
            "import pandas as pd; from hstu_rec.recommend import main; "
            f"tdf = pd.read_parquet('{data_dir}/item_titles.parquet'); "
            "sample = tdf[tdf['title'].str.contains('Coffee|Pizza|Mexican', case=False, na=False)].head(3); "
            "print('Input history:'); "
            "[print('  -', r.title) for r in sample.itertuples()]; "
            f"main('{CONFIG_PATH}', '{data_dir}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
        ],
        cwd=REPO_DIR,
        check=False,
        env=env,
    )


if __name__ == "__main__":
    main()
