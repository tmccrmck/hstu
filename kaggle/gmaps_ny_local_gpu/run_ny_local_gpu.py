"""NY Local-Ranking Ablation on Kaggle 2x T4 GPU (zero re-preprocessing).

Builds directly on our all-time NY record a3_low_rank32 (HR@10=0.0665, NDCG@10=0.0354,
29.3m on 2x T4) and tests two upgrades targeting the error-analysis findings:
  1. ny_cand_cat   : + CandidateCategoryBias (user-conditioned category + price logit head)
  2. ny_oneloc_nbr : + LocalNeighborCrossAttention (OneLoc-style K=8 geo-neighbor cross-attn)
  3. ny_both       : + both CandidateCategoryBias and LocalNeighborCrossAttention

Each variant reports both raw and exclude-seen HR@10/NDCG@10, seen-item Top-10 rates,
and full head/torso/tail + history-length slices over all 630,637 NY test users.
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
CONFIG_PATH = "configs/gmaps_ny.yaml"

BASE_LOWRANK32 = {
    "use_gated_fusion": True,
    "use_semantic_ids": True,
    "semantic_id_levels": 3,
    "semantic_id_codebook_size": 256,
    "semantic_id_aux_weight": 0.0,
    "item_embedding_mode": "low_rank",
    "item_embedding_dim": 32,
}

VARIANTS = {
    "ny_cand_cat": {
        **BASE_LOWRANK32,
        "use_candidate_category_bias": True,
        "use_neighbor_context": False,
    },
    "ny_oneloc_nbr": {
        **BASE_LOWRANK32,
        "use_candidate_category_bias": False,
        "use_neighbor_context": True,
        "neighbor_context_k": 8,
    },
    "ny_both": {
        **BASE_LOWRANK32,
        "use_candidate_category_bias": True,
        "use_neighbor_context": True,
        "neighbor_context_k": 8,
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
    print(f"\n>>> {' '.join(cmd)[:300]}", flush=True)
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
    data_dir = find_mounted_data_dir()
    print(f"Using pre-mounted NY data: {data_dir}", flush=True)

    import yaml
    base_cfg = yaml.safe_load((REPO_DIR / CONFIG_PATH).read_text())

    results: dict[str, dict] = {}
    for name, overrides in VARIANTS.items():
        print(f"\n================ {name} ================", flush=True)
        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"].update(overrides)
        model_dir = OUT_DIR / "runs" / name
        cfg["training"]["model_dir"] = str(model_dir)
        cfg_path = Path(f"/tmp/gmaps_ny_{name}.yaml")
        cfg_path.write_text(yaml.safe_dump(cfg))
        weights_path = model_dir / "model.weights.h5"

        t0 = time.perf_counter()
        try:
            run(
                [sys.executable, "-c", f"from hstu_rec.train import main; main('{cfg_path}', '{data_dir}')"],
                cwd=REPO_DIR,
                env=env,
            )
            train_s = time.perf_counter() - t0
            ckpt_mb = round(weights_path.stat().st_size / (1024 * 1024), 1) if weights_path.exists() else None
            proc = run(
                [
                    sys.executable, "-c",
                    f"from hstu_rec.evaluate import main; main('{cfg_path}', '{data_dir}', '{weights_path}')",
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
        (OUT_DIR / "ny_local_results.json").write_text(json.dumps(results, indent=2))

    print("\n================ NY LOCAL-RANKING RESULTS ================", flush=True)
    print("Reference a3_low_rank32: HR@10=0.0665 NDCG@10=0.0354 (29.3m, 136.3 MB)", flush=True)
    for name, m in results.items():
        slices = m.pop("slices", []) if isinstance(m, dict) else []
        print(f"RESULT {name}: {json.dumps(m)}", flush=True)
        for line in slices:
            print(f"    {line}", flush=True)


if __name__ == "__main__":
    main()
