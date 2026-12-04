"""Eval-only Kaggle 1x T4 GPU kernel for the trained 51-state US HSTU model (2.88M POIs).

Pins to a single T4 (CUDA_VISIBLE_DEVICES=0, zero NCCL), downloads the Epoch 9
checkpoint from WEIGHTS_URL, and runs full-2.88M-POI test evaluation (50,000 US users)
plus nationwide sample recommendations.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
    run(["nvidia-smi"], check=False)

    check_jax = subprocess.run(
        [sys.executable, "-c", "import jax; devs = jax.devices(); print('JAX devices:', devs); assert any(d.platform == 'gpu' for d in devs)"],
    )
    if check_jax.returncode != 0:
        run([sys.executable, "-m", "pip", "install", "-q", "jax[cuda12]"])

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

    # Single-T4 eval config: mixed_float16, eval_batch_size=16, shard_embeddings=False
    import yaml
    cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())
    cfg["training"]["mixed_precision"] = "mixed_float16"
    cfg["training"]["eval_batch_size"] = 16
    cfg["training"]["shard_embeddings"] = False
    gpu_cfg = Path("/tmp/gmaps_us_eval_gpu.yaml")
    gpu_cfg.write_text(yaml.safe_dump(cfg))

    # Full-2.88M-POI catalogue evaluation over 50,000 US test users
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.evaluate import main; main('{gpu_cfg}', '{data_dir}', '{weights_path}', max_eval_users=50000)",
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
            f"main('{gpu_cfg}', '{data_dir}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
        ],
        cwd=REPO_DIR,
        check=False,
        env=env,
    )


if __name__ == "__main__":
    main()
