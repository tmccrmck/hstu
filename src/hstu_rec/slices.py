"""Evaluation slices: target-POI popularity buckets and user history-length buckets.

Pure NumPy so it can be unit-tested without importing TensorFlow / JAX.
"""
from __future__ import annotations

import numpy as np

POPULARITY_NAMES = {1: "head", 2: "torso", 3: "tail"}
LENGTH_EDGES = (20, 50)  # history lengths: [1, 20), [20, 50), [50, ...)


def popularity_buckets(item_probs: np.ndarray, cuts: tuple[float, float] = (1 / 3, 2 / 3)) -> np.ndarray:
    """Bucket items by training-target popularity into equal shares of interactions.

    Items are sorted by descending probability; ``head`` covers the most popular items
    accounting for the first ``cuts[0]`` of training interactions, ``torso`` the next
    ``cuts[1] - cuts[0]``, and ``tail`` the rest. Because test targets follow roughly the
    same distribution, each bucket gets a similar number of test users, so per-bucket
    metrics have similar statistical precision.

    Returns ``int32[V+1]`` with ``0`` for padding (index 0), ``1`` head, ``2`` torso, ``3`` tail.
    """
    probs = np.asarray(item_probs, dtype=np.float64)
    n = probs.shape[0]
    buckets = np.zeros(n, dtype=np.int32)
    if n <= 1:
        return buckets
    real = probs[1:]
    total = float(real.sum())
    if total <= 0.0:
        buckets[1:] = 3
        return buckets
    order = np.argsort(-real, kind="stable")
    # Share of interactions covered *before* each item (so the first item is always head).
    cum_before = (np.cumsum(real[order]) - real[order]) / total
    sorted_buckets = np.where(cum_before < cuts[0], 1, np.where(cum_before < cuts[1], 2, 3))
    buckets[1:][order] = sorted_buckets.astype(np.int32)
    return buckets


def length_bucket_names(edges: tuple[int, ...] = LENGTH_EDGES, max_len: int | None = None) -> dict[int, str]:
    names = {}
    lo = 1
    for i, hi in enumerate(edges):
        names[i] = f"len {lo}-{hi - 1}"
        lo = hi
    last = f"len {lo}+" if max_len is None or lo < max_len else f"len {lo} (capped)"
    names[len(edges)] = last
    return names


def length_buckets(history_lengths: np.ndarray, edges: tuple[int, ...] = LENGTH_EDGES) -> np.ndarray:
    """Map per-user history lengths to bucket indices ``0..len(edges)``."""
    return np.searchsorted(np.asarray(edges), np.asarray(history_lengths), side="right").astype(np.int32)


class SliceAccumulator:
    """Accumulates per-example HR / NDCG into named slices."""

    def __init__(self):
        self._sums: dict[str, list[float]] = {}

    def add(self, slice_name: str, hits: np.ndarray, gains: np.ndarray, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return
        s = self._sums.setdefault(slice_name, [0.0, 0.0, 0])
        s[0] += float(np.sum(hits[m]))
        s[1] += float(np.sum(gains[m]))
        s[2] += int(m.sum())

    def results(self) -> dict[str, dict[str, float]]:
        return {
            name: {"hr@10": h / max(c, 1), "ndcg@10": g / max(c, 1), "n_users": c}
            for name, (h, g, c) in self._sums.items()
        }
