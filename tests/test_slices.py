"""Unit tests for evaluation slices (pure NumPy)."""
from __future__ import annotations

import numpy as np

from hstu_rec.slices import (
    SliceAccumulator,
    length_bucket_names,
    length_buckets,
    popularity_buckets,
)


def test_popularity_buckets_equal_interaction_thirds():
    # One very popular item (50% of mass), then a long flat tail
    probs = np.array([0.0, 0.5] + [0.5 / 100] * 100)
    b = popularity_buckets(probs)
    assert b[0] == 0
    assert b[1] == 1  # the dominant item is head
    # Head covers first 1/3 of mass -> only item 1; torso starts once 1/3 is covered
    assert set(np.unique(b[1:])) == {1, 2, 3}
    mass = {k: probs[b == k].sum() for k in (1, 2, 3)}
    assert mass[1] >= 1 / 3
    # Tail items are all at least as rare as any torso item
    assert probs[b == 3].max() <= probs[b == 2].min() + 1e-12


def test_popularity_buckets_degenerate():
    assert popularity_buckets(np.array([0.0])).tolist() == [0]
    assert popularity_buckets(np.array([0.0, 0.0, 0.0])).tolist() == [0, 3, 3]


def test_length_buckets_and_names():
    lens = np.array([1, 19, 20, 49, 50])
    assert length_buckets(lens).tolist() == [0, 0, 1, 1, 2]
    names = length_bucket_names(max_len=50)
    assert names == {0: "len 1-19", 1: "len 20-49", 2: "len 50 (capped)"}


def test_slice_accumulator():
    acc = SliceAccumulator()
    hits = np.array([1.0, 0.0, 1.0, 1.0])
    gains = np.array([1.0, 0.0, 0.5, 0.25])
    acc.add("a", hits, gains, np.array([True, True, False, False]))
    acc.add("b", hits, gains, np.array([False, False, True, True]))
    acc.add("empty", hits, gains, np.zeros(4, dtype=bool))
    r = acc.results()
    assert r["a"] == {"hr@10": 0.5, "ndcg@10": 0.5, "n_users": 2}
    assert r["b"] == {"hr@10": 1.0, "ndcg@10": 0.375, "n_users": 2}
    assert "empty" not in r
