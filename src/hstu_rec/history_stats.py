"""Measure user history lengths (after the same dedup + k-core filtering as preprocessing).

Answers: how many users / test examples / training interactions are cut off by
``max_sequence_length``, and would 100 / 200 help?

Usage::

    uv run python -m hstu_rec.history_stats configs/gmaps_ny.yaml
"""
from __future__ import annotations

import json
import sys

import numpy as np

DEFAULT_CAPS = (20, 50, 100, 200, 500)


def history_length_report(user_codes: np.ndarray, caps: tuple[int, ...] = DEFAULT_CAPS) -> dict:
    """Summarize per-user interaction counts.

    With leave-last-out splits, a user with ``n`` interactions has a test input of
    ``n - 1`` items and training inputs drawn from the first ``n - 3`` items, so:

    - ``test_truncated[L]``: fraction of test users whose input history exceeds ``L``.
    - ``train_interactions_dropped[L]``: fraction of training input interactions that fall
      outside the most recent ``L`` (i.e. never seen by the model at length ``L``).
    """
    lengths = np.bincount(np.asarray(user_codes, dtype=np.int64))
    lengths = lengths[lengths > 0]
    n = lengths.astype(np.int64)
    test_hist = n - 1
    train_hist = np.maximum(n - 3, 0)
    total_train = max(int(train_hist.sum()), 1)
    pct = np.percentile(n, [50, 75, 90, 95, 99]).tolist()
    return {
        "num_users": int(n.size),
        "num_interactions": int(n.sum()),
        "length_mean": float(n.mean()),
        "length_percentiles": dict(zip(["p50", "p75", "p90", "p95", "p99"], [float(p) for p in pct])),
        "length_max": int(n.max()),
        "test_truncated": {str(c): float(np.mean(test_hist > c)) for c in caps},
        "train_interactions_dropped": {
            str(c): float(np.maximum(train_hist - c, 0).sum() / total_train) for c in caps
        },
    }


def format_report(name: str, r: dict) -> str:
    p = r["length_percentiles"]
    lines = [
        f"=== History lengths: {name} ===",
        f"users={r['num_users']:,}  interactions={r['num_interactions']:,}  mean={r['length_mean']:.1f}",
        f"length p50={p['p50']:.0f} p75={p['p75']:.0f} p90={p['p90']:.0f} p95={p['p95']:.0f} "
        f"p99={p['p99']:.0f} max={r['length_max']:,}",
        f"{'L':>6} | {'test users cut off':>18} | {'train interactions dropped':>26}",
    ]
    for c, frac in r["test_truncated"].items():
        lines.append(f"{c:>6} | {100 * frac:>17.2f}% | {100 * r['train_interactions_dropped'][c]:>25.2f}%")
    return "\n".join(lines)


def main(config_path: str | None = None) -> dict:
    import tempfile
    from pathlib import Path

    from hstu_rec.dataset import load_config
    from hstu_rec.preprocess import google_maps as gm

    config_path = config_path or sys.argv[1]
    config = load_config(config_path)
    if config.dataset.format != "google_maps":
        raise ValueError("history_stats currently supports format: google_maps")
    review_urls, _ = gm.resolve_google_maps_urls(
        states=config.dataset.states,
        review_url=config.dataset.review_url,
        meta_url=config.dataset.meta_url,
    )
    multi_state = len(review_urls) > 1
    cache = Path(tempfile.gettempdir()) / f"gmaps_hist_{config.dataset.name}"
    u_np, _, _, _, _ = gm.load_google_maps_arrays(
        review_urls,
        min_interactions=config.dataset.min_interactions,
        download_cache_dir=cache,
        cleanup_downloads=multi_state,
    )
    report = history_length_report(u_np)
    report["dataset"] = config.dataset.name
    report["current_max_sequence_length"] = config.model.max_sequence_length
    print(format_report(config.dataset.name, report), flush=True)
    print("JSON " + json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    main()
