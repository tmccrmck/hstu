"""Stage 2 Kaggle TPU kernel: train + evaluate HSTU on pre-mounted Google Maps NY data.

Uses Kaggle's 8-core TPU v5e VM (native JAX + mixed_bfloat16 + Keras DataParallel)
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
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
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


def find_mounted_data_dir() -> Path:
    matches = list(Path("/kaggle/input").rglob("vocab_size.txt"))
    if not matches:
        print("Contents of /kaggle/input:", list(Path("/kaggle/input").rglob("*"))[:30], flush=True)
        raise FileNotFoundError("Could not find vocab_size.txt under /kaggle/input")
    return matches[0].parent


def fix_tpu_env() -> None:
    """Log TPU diagnostics and sanitize Kaggle's broken TPU_* WARNING env vars."""
    tpu_env = {k: v for k, v in sorted(os.environ.items()) if any(p in k for p in ("TPU", "PJRT", "XLA"))}
    print("Initial TPU/XLA env:", tpu_env, flush=True)
    for dev_dir in ("/dev/vfio", "/dev"):
        p = Path(dev_dir)
        if p.exists():
            entries = sorted(x.name for x in p.iterdir() if dev_dir == "/dev/vfio" or "accel" in x.name or "tpu" in x.name)
            if entries:
                print(f"Devices in {dev_dir}: {entries}", flush=True)

    defaults = {
        "TPU_ACCELERATOR_TYPE": "v5litepod-8",
        "TPU_WORKER_HOSTNAMES": "localhost",
        "TPU_WORKER_ID": "0",
        "TPU_HOST_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_HOST_BOUNDS": "2,4,1",
        "TPU_SKIP_MDS_QUERY": "1",
    }
    for key, val in defaults.items():
        cur = os.environ.get(key, "")
        if not cur or cur.startswith("WARNING"):
            os.environ[key] = val
    print(
        "Sanitized TPU env:",
        {k: os.environ.get(k) for k in defaults},
        flush=True,
    )


def main() -> None:
    fix_tpu_env()

    # Ensure JAX sees all 8 TPU v5e cores (install jax[tpu] if image ships CPU-only jax)
    check_tpu = subprocess.run(
        [sys.executable, "-c", "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'tpu'"],
    )
    if check_tpu.returncode != 0:
        print("Installing jax[tpu] for TPU v5e-8...", flush=True)
        run([
            sys.executable, "-m", "pip", "install", "-q",
            "jax[tpu]", "-f", "https://storage.googleapis.com/jax-releases/libtpu_releases.html",
        ])

    # Freeze TPU JAX stack so subsequent pip installs never overwrite libtpu/jaxlib
    run([
        "bash", "-c",
        f"{sys.executable} -m pip freeze | grep -iE '^(jax|jaxlib|libtpu|tensorflow|keras)==' > /tmp/tpu_constraints.txt",
    ], check=False)

    if not REPO_DIR.exists():
        run(["git", "clone", "--recurse-submodules", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    run([
        sys.executable, "-m", "pip", "install", "-q",
        "-c", "/tmp/tpu_constraints.txt",
        "fiddle", "clu", "chex", "einops", "jaxtyping",
        "keras-hub", "orbax-checkpoint", "optax", "flax",
    ])

    # Fail fast if TPU is not active after pip install
    run([
        sys.executable, "-c",
        "import jax; devs = jax.devices(); print('Post-pip JAX devices:', devs); "
        "assert jax.default_backend() == 'tpu' and len(devs) >= 8, f'Expected 8 TPU cores, got {devs}'",
    ])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/vendor/RecML:{REPO_DIR}/src"

    data_dir = find_mounted_data_dir()
    print(f"Using pre-mounted data: {data_dir}", flush=True)

    # Tune config for 8-core TPU v5e: bfloat16, batch_size=512 (64/core), 1024 MXU-aligned negatives
    import yaml
    cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())
    cfg["model"]["learning_rate"] = 0.002
    cfg["training"]["batch_size"] = 512
    cfg["training"]["train_steps"] = 10000      # 5.12M sequences (~8.1 epochs over 630k NY users!)
    cfg["training"]["steps_per_loop"] = 200
    cfg["training"]["steps_per_eval"] = 64      # 32,768 val users per eval
    cfg["training"]["num_sampled"] = 1024       # multiple of 128 for TPU MXU
    cfg["training"]["mixed_precision"] = "mixed_bfloat16"
    tpu_cfg = Path("/tmp/gmaps_ny_tpu.yaml")
    tpu_cfg.write_text(yaml.safe_dump(cfg))

    # Train across all 8 TPU cores via Keras DataParallel
    run(
        [sys.executable, "-c", f"from hstu_rec.train import main; main('{tpu_cfg}', '{data_dir}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Full-catalogue evaluation
    weights_path = REPO_DIR / "runs" / "gmaps_ny" / "model.weights.h5"
    run(
        [sys.executable, "-c", f"from hstu_rec.evaluate import main; main('{tpu_cfg}', '{data_dir}', '{weights_path}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Sample NY recommendations
    run(
        [
            sys.executable, "-c",
            "import pandas as pd; from hstu_rec.recommend import main; "
            f"tdf = pd.read_parquet('{data_dir}/item_titles.parquet'); "
            "sample = tdf[tdf['title'].str.contains('restaurant|Coffee', case=False, na=False)].head(3); "
            "print('Input history:'); "
            "[print('  -', r.title) for r in sample.itertuples()]; "
            f"main('{tpu_cfg}', '{data_dir}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
        ],
        cwd=REPO_DIR,
        check=False,
        env=env,
    )

    if weights_path.exists():
        shutil.copy2(weights_path, OUT_DIR / "gmaps_ny_tpu_model.weights.h5")


if __name__ == "__main__":
    main()
