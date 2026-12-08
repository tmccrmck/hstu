"""Stage 2 Kaggle TPU kernel: train + evaluate HSTU on all 51 US states Google Maps data.

Uses Kaggle's 8-core TPU v5e VM (native JAX + mixed_bfloat16 + Keras DataParallel)
reading preprocessed GZIP TFRecords + KD-tree + MiniLM embeddings from
``trentmccormick/hstu-rec-gmaps-us-preprocess``.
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
CONFIG_PATH = "configs/gmaps_us_geo_probe.yaml"
MAX_EPOCHS = 2          # 2-epoch probe (~1h 15m) inside remaining 2h TPU quota; keeps 50k LR schedule
RUN_TEST_EVAL = False   # Skip 32m 250k test eval for probe; compare val HR@10/NDCG@10 vs tpu-v7 Ep 1-2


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
    # Verify all 8 TPU v5e cores are active (python-tpuvm ships JAX + libtpu pre-installed)
    check_tpu = subprocess.run(
        [sys.executable, "-c", "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'tpu' and len(devs) >= 8"],
    )
    if check_tpu.returncode != 0:
        run([
            sys.executable, "-m", "pip", "install", "-q",
            "jax[tpu]", "-f", "https://storage.googleapis.com/jax-releases/libtpu_releases.html",
        ])
        run([
            sys.executable, "-c",
            "import jax; devs = jax.devices(); print('Post-pip JAX devices:', devs); "
            "assert jax.default_backend() == 'tpu' and len(devs) >= 8, f'Expected 8 TPU cores, got {devs}'",
        ])

    # Verify TensorFlow (used on CPU for tf.data GZIP TFRecord reading) imports cleanly.
    # Kaggle's python-tpuvm image can ship a broken TF wheel overlay with stale .so files.
    check_tf = subprocess.run(
        [sys.executable, "-c", "import tensorflow as tf; print('TF:', tf.__version__)"],
    )
    if check_tf.returncode != 0:
        print("Pre-installed TensorFlow failed to import; reinstalling tensorflow-cpu...", flush=True)
        run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "tensorflow", "tensorflow-cpu", "tensorflow-tpu"],
            check=False,
        )
        import site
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

    data_dir = find_mounted_data_dir()
    print(f"Using pre-mounted 51-state US data: {data_dir}", flush=True)

    # Persist best val_loss checkpoints directly under /kaggle/working so weights
    # survive even if a long run is interrupted.
    import yaml
    cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())
    ckpt_dir = OUT_DIR / "runs" / "gmaps_us"
    cfg["training"]["model_dir"] = str(ckpt_dir)
    tpu_cfg = Path("/tmp/gmaps_us_tpu.yaml")
    tpu_cfg.write_text(yaml.safe_dump(cfg))

    # Train across all 8 TPU v5e cores via Keras ModelParallel
    print(
        "Baseline tpu-v7 reference (geo_loss_weight=0.0): "
        "Ep 1 val_hr=0.0487 val_ndcg=0.0233 | Ep 2 val_hr=0.0548 val_ndcg=0.0265",
        flush=True,
    )
    run(
        [
            sys.executable, "-c",
            f"from hstu_rec.train import main; main('{tpu_cfg}', '{data_dir}', max_epochs={MAX_EPOCHS!r})",
        ],
        cwd=REPO_DIR,
        env=env,
    )

    weights_path = ckpt_dir / "model.weights.h5"
    if RUN_TEST_EVAL:
        # Full-catalogue evaluation over 250,000 nationwide US test users (~2.88M POIs, +/-0.0005 SE) + slices
        run(
            [
                sys.executable, "-c",
                f"from hstu_rec.evaluate import main; main('{tpu_cfg}', '{data_dir}', '{weights_path}', max_eval_users=250000)",
            ],
            cwd=REPO_DIR,
            env=env,
        )

        # Sample nationwide recommendations (check=False so optional inference never fails the run)
        run(
            [
                sys.executable, "-c",
                "import pandas as pd; from hstu_rec.recommend import main; "
                f"tdf = pd.read_parquet('{data_dir}/item_titles.parquet'); "
                "sample = tdf[tdf['title'].str.contains('Coffee|Pizza|Mexican', case=False, na=False)].head(3); "
                "print('Input history:'); "
                "[print('  -', r.title) for r in sample.itertuples()]; "
                f"main('{tpu_cfg}', '{data_dir}', '{weights_path}', ','.join(sample['parent_asin']), top_k=10)",
            ],
            cwd=REPO_DIR,
            check=False,
            env=env,
        )
    else:
        print("Skipping 250k test eval (RUN_TEST_EVAL=False for 2-epoch probe).", flush=True)
    print(f"Final checkpoint persisted at: {weights_path}", flush=True)


if __name__ == "__main__":
    main()
