"""51-state US HSTU training + 250k nationwide sliced eval on Kaggle 2x T4 GPU (Track A3 low_rank32).

Single-variable comparison against tpu-v7 (flat 2.88M x 256, 8.9 GB ckpt, HR@10=0.0492 / NDCG@10=0.0239)
on the exact same shuffled 51-state dataset (trentmccormick/hstu-rec-gmaps-us-shuffled-data):
  - item_embedding_mode: low_rank, item_embedding_dim: 32 (~1.1 GB ckpt, fits 2x T4 DataParallel!)
  - shard_embeddings: false (DataParallel across both T4s — avoids ModelParallel NCCL deadlock)
  - 6 epochs (30,000 steps) + chunked precomputed-table fast validation (0 KB MLIR capture)
  - Full-catalogue 250,000-user nationwide test eval with head/torso/tail & history-length slices
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT_DIR = Path("/kaggle/working")
CONFIG_PATH = "configs/gmaps_us_emb_profile_gpu.yaml"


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
        raise FileNotFoundError("Could not find vocab_size.txt under /kaggle/input")
    return matches[0].parent


def ensure_gpu() -> None:
    subprocess.run(["nvidia-smi"])
    check = subprocess.run(
        [
            sys.executable, "-c",
            "import jax; d = jax.devices(); print('JAX devices:', d); "
            "assert any(x.platform == 'gpu' for x in d)",
        ],
    )
    if check.returncode != 0:
        run([sys.executable, "-m", "pip", "install", "-q", "jax[cuda12]"])


def main() -> None:
    ensure_gpu()
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"
    data_dir = find_mounted_data_dir()
    print(f"Using pre-mounted 51-state US shuffled data: {data_dir}", flush=True)
    print(
        "Baseline references (250k nationwide test): "
        "tpu-v7 (flat 8.9GB) HR@10=0.0492 NDCG@10=0.0239 | "
        "gpu-v8 (low_rank32 1.8GB, 6ep) HR@10=0.0496 NDCG@10=0.0239 "
        "(tail=0.0158, len50=0.0335, Ep 6 val_hr=0.0624 val_ndcg=0.0302)",
        flush=True,
    )

    import yaml
    cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())
    ckpt_dir = OUT_DIR / "runs" / "gmaps_us_emb_profile"
    cfg["training"]["model_dir"] = str(ckpt_dir)
    gpu_cfg = Path("/tmp/gmaps_us_emb_profile_gpu.yaml")
    gpu_cfg.write_text(yaml.safe_dump(cfg))

    # Stage 1: Train 8 epochs across 2x T4 DataParallel with fast precomputed-table validation
    run(
        [sys.executable, "-c", f"from hstu_rec.train import main; main('{gpu_cfg}', '{data_dir}')"],
        cwd=REPO_DIR,
        env=env,
    )

    weights_path = ckpt_dir / "model.weights.h5"
    if weights_path.exists():
        size_mb = weights_path.stat().st_size / (1024 * 1024)
        print(f"Saved best checkpoint: {weights_path} ({size_mb:.1f} MB)", flush=True)

    # Stage 2: Full-catalogue 250,000-user nationwide test eval + slices (disable XLA autotune redzone for 1x T4)
    eval_env = env.copy()
    eval_env["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.evaluate import main; main('{gpu_cfg}', '{data_dir}', '{weights_path}', max_eval_users=250000)",
        ],
        cwd=REPO_DIR,
        env=eval_env,
    )

    # Stage 3: Sample nationwide recommendations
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
        env=eval_env,
    )
    print(f"Final checkpoint persisted at: {weights_path}", flush=True)


if __name__ == "__main__":
    main()
