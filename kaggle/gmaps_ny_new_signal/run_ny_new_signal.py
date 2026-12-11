"""NY New-Signal Ablation on Kaggle 2x T4 GPU.

Step 1 (~2 min): Rewrites deduped, user-shuffled NY TFRecords (adding target_timestamps /
target_timestamp) and item_metadata.npz (adding top-3 multi_category_ids, avg_ratings,
num_reviews) using fixed_item_map from the mounted NY preprocess kernel so frozen
item_title_embs.npy (MiniLM) is reused verbatim with zero re-encoding.

Step 2 (~2.7h total on 2x T4): Clean 5-way ablation on top of a3_low_rank32
(eval_exclude_seen=True, val_ndcg_at_10_no_seen checkpointing, 623k test users):
  1. ny_all         : target_time + rich_metadata + exclude_emb_weight_decay
  2. ny_base        : exact a3_low_rank32 baseline on the same deduped NY dataset
  3. ny_target_time : + use_target_time only (local hour, dow, delta_t since last)
  4. ny_rich_meta   : + use_rich_metadata only (top-3 categories + avg_rating + log(reviews))
  5. ny_no_emb_wd   : + exclude_emb_weight_decay only (no AdamW decay on item embeddings)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT_DIR = Path("/kaggle/working")
NEW_DATA_DIR = Path("/tmp/gmaps_ny_rich")
CONFIG_PATH = "configs/gmaps_ny.yaml"

BASE_MODEL = {
    "use_gated_fusion": True,
    "use_semantic_ids": True,
    "semantic_id_levels": 3,
    "semantic_id_codebook_size": 256,
    "semantic_id_aux_weight": 0.0,
    "item_embedding_mode": "low_rank",
    "item_embedding_dim": 32,
}

VARIANTS = {
    "ny_all": {
        **BASE_MODEL,
        "use_target_time": True,
        "use_rich_metadata": True,
        "exclude_emb_weight_decay": True,
    },
    "ny_base": {
        **BASE_MODEL,
        "use_target_time": False,
        "use_rich_metadata": False,
        "exclude_emb_weight_decay": False,
    },
    "ny_target_time": {
        **BASE_MODEL,
        "use_target_time": True,
        "use_rich_metadata": False,
        "exclude_emb_weight_decay": False,
    },
    "ny_rich_meta": {
        **BASE_MODEL,
        "use_target_time": False,
        "use_rich_metadata": True,
        "exclude_emb_weight_decay": False,
    },
    "ny_no_emb_wd": {
        **BASE_MODEL,
        "use_target_time": False,
        "use_rich_metadata": False,
        "exclude_emb_weight_decay": True,
    },
}


def run(
    cmd: list[str],
    cwd: Path | None = None,
    check: bool = True,
    env: dict | None = None,
    capture: bool = False,
):
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)[:320]}", flush=True)
    if capture:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr[-4000:])
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)[:300]}")
    return proc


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


def build_rich_ny_dataset(old_data_dir: Path, new_data_dir: Path, env: dict) -> None:
    """Build deduped NY TFRecords (with target_timestamps) + rich item_metadata.npz reusing MiniLM."""
    print(f"\n================ REBUILD NY RICH DATA ({new_data_dir}) ================", flush=True)
    code = f"""
import os
from pathlib import Path
import pandas as pd
from hstu_rec.dataset import load_config
from hstu_rec.preprocess.google_maps import load_google_maps_arrays, write_google_maps_metadata
from hstu_rec.preprocess.tfrecords import write_tfrecords_from_arrays

old_dir = Path({str(old_data_dir)!r})
out_dir = Path({str(new_data_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
cfg = load_config({CONFIG_PATH!r})

imap_df = pd.read_parquet(old_dir / 'item_map.parquet')
fixed_item_map = dict(zip(imap_df['parent_asin'], imap_df['item_id'].astype(int)))
print(f'Reusing fixed_item_map with {{len(fixed_item_map):,}} items from {{old_dir}}', flush=True)

u_np, g_np, t_np, r_np, gid_list = load_google_maps_arrays(
    cfg.dataset.review_url,
    min_interactions=cfg.dataset.min_interactions,
    download_cache_dir='/tmp/gmaps_cache',
    cleanup_downloads=True,
)
write_tfrecords_from_arrays(
    u_np, g_np, t_np, r_np, gid_list,
    max_seq_len=cfg.model.max_sequence_length,
    output_dir=out_dir,
    fixed_item_map=fixed_item_map,
    shuffle_users=True,
)
meta_stats = write_google_maps_metadata(
    cfg.dataset.meta_url,
    out_dir,
    max_cells=cfg.dataset.max_geo_cells,
    download_cache_dir='/tmp/gmaps_cache',
    cleanup_downloads=True,
)
print('Metadata stats:', meta_stats, flush=True)

# Symlink cached MiniLM embeddings (100% aligned via fixed_item_map)
src_embs = old_dir / 'item_title_embs.npy'
dst_embs = out_dir / 'item_title_embs.npy'
if not dst_embs.exists():
    os.symlink(src_embs, dst_embs)
print('Linked cached MiniLM embeddings:', dst_embs, '->', src_embs, flush=True)
"""
    run([sys.executable, "-c", code], cwd=REPO_DIR, env=env)


def parse_metrics(stdout: str) -> dict:
    out: dict[str, object] = {}
    for line in stdout.splitlines():
        if line.startswith("HR@10                :"):
            out["hr@10"] = float(line.split(":")[1])
        elif line.startswith("NDCG@10              :"):
            out["ndcg@10"] = float(line.split(":")[1])
        elif line.startswith("HR@10 (exclude seen) :"):
            out["hr@10_no_seen"] = float(line.split(":")[1])
        elif line.startswith("NDCG@10 (excl. seen) :"):
            out["ndcg@10_no_seen"] = float(line.split(":")[1])
        elif line.startswith("Seen in raw Top-10   :"):
            out["seen_info"] = line.split(":", 1)[1].strip()
        elif line.startswith("Test users evaluated"):
            out["n_users"] = int(line.split(":")[1])
    return out


def main() -> None:
    ensure_gpu()
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"
    old_data_dir = find_mounted_data_dir()
    build_rich_ny_dataset(old_data_dir, NEW_DATA_DIR, env)

    import yaml
    base_cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())

    results: dict[str, dict] = {}
    for name, overrides in VARIANTS.items():
        print(f"\n================ {name} ================", flush=True)
        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"].update(overrides)
        model_dir = OUT_DIR / "runs" / name
        cfg["training"]["model_dir"] = str(model_dir)
        cfg["training"]["eval_exclude_seen"] = True
        cfg_path = Path(f"/tmp/gmaps_ny_{name}.yaml")
        cfg_path.write_text(yaml.safe_dump(cfg))
        weights_path = model_dir / "model.weights.h5"

        t0 = time.perf_counter()
        try:
            run(
                [sys.executable, "-c", f"from hstu_rec.train import main; main('{cfg_path}', '{NEW_DATA_DIR}')"],
                cwd=REPO_DIR,
                env=env,
            )
            train_s = time.perf_counter() - t0
            ckpt_mb = round(weights_path.stat().st_size / (1024 * 1024), 1) if weights_path.exists() else None
            proc = run(
                [
                    sys.executable, "-c",
                    f"from hstu_rec.evaluate import main; main('{cfg_path}', '{NEW_DATA_DIR}', '{weights_path}')",
                ],
                cwd=REPO_DIR,
                env=env,
                capture=True,
            )
            metrics = parse_metrics(proc.stdout)
            metrics["slices"] = [l for l in proc.stdout.splitlines() if l.startswith("SLICE")]
            metrics["train_min"] = round(train_s / 60.0, 1)
            metrics["ckpt_mb"] = ckpt_mb
            results[name] = metrics
        except Exception as exc:
            print(f"!!! {name} failed: {exc}", flush=True)
            results[name] = {"error": str(exc)[:200]}
        (OUT_DIR / "ny_new_signal_results.json").write_text(json.dumps(results, indent=2))

    print("\n================ NY NEW-SIGNAL ABLATION RESULTS ================", flush=True)
    for name, m in results.items():
        slices = m.pop("slices", []) if isinstance(m, dict) else []
        print(f"RESULT {name}: {json.dumps(m)}", flush=True)
        for line in slices:
            print(f"    {line}", flush=True)


if __name__ == "__main__":
    main()
