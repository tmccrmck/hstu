"""Kaggle CPU kernel: measure user history lengths for a Google Maps config.

CPU-only, so it uses no GPU/TPU quota. ``CONFIG`` is overridden per kernel at push time
(NY and all-51-states run as separate kernels so the fast NY result isn't stuck behind
the ~2h US ingest).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

CONFIG = globals().get("CONFIG", "configs/gmaps_ny.yaml")
REPO_URL = "https://github.com/tmccrmck/hstu.git"
REPO_DIR = Path("/tmp/hstu")
OUT_DIR = Path("/kaggle/working")


def run(cmd, cwd=None, env=None):
    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)[:200]}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr[-3000:])
    print(f"<<< exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode})")
    return proc.stdout


def main():
    if not REPO_DIR.exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    run(["git", "log", "-1", "--oneline"], cwd=REPO_DIR)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_DIR}/src"
    out = run(
        [sys.executable, "-c", f"from hstu_rec.history_stats import main; main('{CONFIG}')"],
        cwd=REPO_DIR, env=env,
    )
    for line in out.splitlines():
        if line.startswith("JSON "):
            name = Path(CONFIG).stem
            (OUT_DIR / f"history_lengths_{name}.json").write_text(line[5:])


if __name__ == "__main__":
    main()
