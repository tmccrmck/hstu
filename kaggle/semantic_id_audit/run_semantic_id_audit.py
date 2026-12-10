"""CPU-only Semantic ID audit on real NY (158k POIs) and 51-state US (2.88M POIs).

Measures per-level utilization & normalized entropy (soft collapse), full-code collision
rate & bucket percentiles, geographic spread, and next-visit prefix match lift over
50,000 val.tfrecord transitions. Also compares L=3 vs L=4 on US.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def find_data_dirs() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for vocab in sorted(Path("/kaggle/input").rglob("vocab_size.txt")):
        parent = vocab.parent
        v = int(vocab.read_text().strip())
        label = f"{parent.name}_V{v}"
        found[label] = parent
    if not found:
        raise FileNotFoundError("No vocab_size.txt found under /kaggle/input")
    return found


def main() -> None:
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"

    dirs = find_data_dirs()
    for label, d in dirs.items():
        print(f"\n================ AUDIT {label} (L=3, K=256) ================", flush=True)
        run(
            [
                sys.executable, "-m", "hstu_rec.preprocess.semantic_ids",
                "--data", str(d), "--num-levels", "3", "--codebook-size", "256", "--max-val", "50000",
            ],
            cwd=REPO_DIR,
            env=env,
        )
        # Also compare L=4 to see how much a 4th RQ-KMeans level reduces collisions
        print(f"\n================ AUDIT {label} (L=4, K=256) ================", flush=True)
        run(
            [
                sys.executable, "-m", "hstu_rec.preprocess.semantic_ids",
                "--data", str(d), "--num-levels", "4", "--codebook-size", "256", "--max-val", "50000",
            ],
            cwd=REPO_DIR,
            env=env,
        )


if __name__ == "__main__":
    main()
