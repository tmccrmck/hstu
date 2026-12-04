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
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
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


def download_ranged(url: str, dest: Path, chunk_size: int = 64 * 1024 * 1024, workers: int = 8) -> None:
    """Download a large file via parallel HTTP Range requests with per-chunk retries."""
    from concurrent.futures import ThreadPoolExecutor
    import urllib.request

    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        total = int(cr.split("/")[-1])
    print(f"Downloading {total / 1e9:.2f} GB to {dest} via {workers} parallel Range streams...", flush=True)

    # Pre-allocate destination file so threads can pwrite disjoint byte ranges
    with open(dest, "wb") as f:
        f.truncate(total)
    fd = os.open(str(dest), os.O_WRONLY)

    ranges = [(s, min(s + chunk_size - 1, total - 1)) for s in range(0, total, chunk_size)]

    def fetch_chunk(span: tuple[int, int]) -> int:
        start, end = span
        expected = end - start + 1
        for attempt in range(1, 6):
            try:
                r = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(r, timeout=120) as resp:
                    buf = bytearray()
                    while True:
                        part = resp.read(1024 * 1024)
                        if not part:
                            break
                        buf.extend(part)
                if len(buf) != expected:
                    raise IOError(f"Short read {len(buf)} != {expected} for {start}-{end}")
                os.pwrite(fd, buf, start)
                return expected
            except Exception as exc:
                if attempt == 5:
                    raise
                print(f"  chunk {start}-{end} attempt {attempt} failed ({exc}); retrying...", flush=True)
                time.sleep(2 * attempt)
        return 0

    try:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for nbytes in pool.map(fetch_chunk, ranges):
                done += nbytes
                if done == total or done % (1024 * 1024 * 1024) < chunk_size:
                    dt = time.perf_counter() - t0
                    print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB ({done / 1e6 / max(dt, 1e-3):.1f} MB/s)", flush=True)
    finally:
        os.close(fd)
    print(f"Download complete in {time.perf_counter() - t0:.1f}s", flush=True)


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
        download_ranged(weights_url, weights_path)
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
