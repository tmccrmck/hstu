"""Stage 2 Kaggle GPU kernel: train + evaluate HSTU on all 51 US states (2.88M POIs).

Reads pre-mounted 64-shard GZIP TFRecords + 64-NN KD-tree + MiniLM embeddings from
``trentmccormick/hstu-rec-gmaps-us-preprocess`` (0s preprocess) and trains across
both Kaggle T4 GPUs using Keras 3 ModelParallel (sharded item_embedding + title_embs,
data-parallel batches) in mixed_float16.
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
# Route multi-GPU NCCL over PCIe/SHM rather than broken P2P on Kaggle's non-NVLink 2x T4 VMs
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT_DIR = Path("/kaggle/working")
CONFIG_PATH = "configs/gmaps_us.yaml"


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

    # 60-second 2x GPU collective self-test: if NCCL works with NCCL_P2P_DISABLE=1,
    # run full model_dim=256 ModelParallel across both T4s; otherwise fall back cleanly
    # to single T4 (model_dim=128) with zero NCCL and zero wasted quota.
    nccl_probe = (
        "import jax, jax.numpy as jnp; "
        "from jax.sharding import Mesh, NamedSharding, PartitionSpec as P; "
        "devs = [d for d in jax.devices() if d.platform == 'gpu']; "
        "print('GPU devices:', devs); "
        "assert len(devs) >= 2, f'Expected >=2 GPUs, got {len(devs)}'; "
        "mesh = Mesh(devs[:2], ('model',)); "
        "sharding = NamedSharding(mesh, P(None, 'model')); "
        "x = jax.device_put(jnp.ones((64, 64), dtype=jnp.float32), sharding); "
        "y = jax.jit(lambda a: jnp.sum(a @ a.T))(x); "
        "y.block_until_ready(); "
        "print('2x GPU GSPMD/NCCL self-test PASSED:', float(y))"
    )
    use_multi_gpu = False
    try:
        probe = subprocess.run(
            [sys.executable, "-c", nccl_probe],
            env=env,
            timeout=60,
        )
        use_multi_gpu = probe.returncode == 0
    except subprocess.TimeoutExpired:
        print("2x GPU NCCL self-test TIMED OUT after 60s; falling back to single T4.", flush=True)

    data_dir = find_mounted_data_dir()
    print(f"Using pre-mounted 51-state US data: {data_dir}", flush=True)

    import yaml
    cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())
    cfg["model"]["learning_rate"] = 0.0015
    cfg["training"]["batch_size"] = 256
    cfg["training"]["eval_batch_size"] = 32
    cfg["training"]["train_steps"] = 25000      # 6.4M sequences across all 51 US states
    cfg["training"]["steps_per_loop"] = 5000    # 5 validations
    cfg["training"]["steps_per_eval"] = 50      # 1,600 val users per check
    cfg["training"]["steps_per_execution"] = 25
    cfg["training"]["num_sampled"] = 512
    cfg["training"]["num_geo_negatives"] = 4
    cfg["training"]["mixed_precision"] = "mixed_float16"

    if use_multi_gpu:
        print("Mode: 2x T4 ModelParallel (model_dim=256, num_heads=8, shard_embeddings=True)", flush=True)
        cfg["model"]["model_dim"] = 256
        cfg["model"]["num_heads"] = 8
        cfg["training"]["shard_embeddings"] = True
    else:
        print("Mode: 1x T4 fallback (model_dim=128, num_heads=4, shard_embeddings=False)", flush=True)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        cfg["model"]["model_dim"] = 128
        cfg["model"]["num_heads"] = 4
        cfg["training"]["shard_embeddings"] = False

    gpu_cfg = Path("/tmp/gmaps_us_gpu.yaml")
    gpu_cfg.write_text(yaml.safe_dump(cfg))

    # Train HSTU on all 51 US states
    run(
        [sys.executable, "-c", f"from hstu_rec.train import main; main('{gpu_cfg}', '{data_dir}')"],
        cwd=REPO_DIR,
        env=env,
    )

    # Full-2.88M-POI catalogue evaluation over 20,000 US test users
    weights_path = REPO_DIR / "runs" / "gmaps_us" / "model.weights.h5"
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.evaluate import main; main('{gpu_cfg}', '{data_dir}', '{weights_path}', max_eval_users=20000)",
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

    if weights_path.exists():
        shutil.copy2(weights_path, OUT_DIR / "gmaps_us_gpu_model.weights.h5")


if __name__ == "__main__":
    main()
