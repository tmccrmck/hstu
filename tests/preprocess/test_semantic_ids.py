"""Unit tests for geographic-aware Residual K-Means Semantic IDs."""
from __future__ import annotations

import numpy as np

from hstu_rec.preprocess.semantic_ids import (
    build_geo_semantic_ids,
    load_or_build_semantic_ids,
    load_semantic_ids,
    write_semantic_ids,
)


def test_build_geo_semantic_ids_shapes_and_padding():
    rng = np.random.default_rng(0)
    V = 200
    meta = {
        "latitudes": np.concatenate([[0.0], rng.uniform(40.5, 41.0, size=V)]).astype(np.float32),
        "longitudes": np.concatenate([[0.0], rng.uniform(-74.2, -73.7, size=V)]).astype(np.float32),
    }
    titles = rng.standard_normal((V + 1, 32)).astype(np.float16)
    titles[0] = 0.0

    codes, stats = build_geo_semantic_ids(
        meta, titles, num_levels=3, codebook_size=16, n_iters=10, seed=42
    )
    assert codes.shape == (V + 1, 3)
    assert codes.dtype == np.int32
    assert np.all(codes[0] == 0)
    assert int(codes[1:].min()) >= 1
    assert int(codes[1:].max()) <= 16
    assert stats["num_items"] == V
    assert stats["unique_tuples"] > 50
    assert stats["mean_l1_spread_km"] is not None and stats["mean_l1_spread_km"] < 25.0


def test_geo_semantic_ids_group_nearby_pois():
    rng = np.random.default_rng(1)
    # Two well-separated cities (NYC vs LA) with identical random text noise
    n_city = 100
    nyc_lat = rng.normal(40.75, 0.02, size=n_city)
    nyc_lon = rng.normal(-73.98, 0.02, size=n_city)
    la_lat = rng.normal(34.05, 0.02, size=n_city)
    la_lon = rng.normal(-118.25, 0.02, size=n_city)
    meta = {
        "latitudes": np.concatenate([[0.0], nyc_lat, la_lat]).astype(np.float32),
        "longitudes": np.concatenate([[0.0], nyc_lon, la_lon]).astype(np.float32),
    }
    titles = rng.standard_normal((2 * n_city + 1, 16)).astype(np.float32)
    codes, _ = build_geo_semantic_ids(
        meta, titles, num_levels=2, codebook_size=4, geo_weight=2.0, n_iters=15, seed=7
    )
    nyc_l1 = set(codes[1 : 1 + n_city, 0].tolist())
    la_l1 = set(codes[1 + n_city :, 0].tolist())
    assert nyc_l1.isdisjoint(la_l1), f"Expected disjoint L1 codes for NYC vs LA, got {nyc_l1} & {la_l1}"


def test_write_and_load_semantic_ids_roundtrip(tmp_path):
    codes = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6]], dtype=np.int32)
    write_semantic_ids(tmp_path, codes)
    loaded = load_semantic_ids(tmp_path)
    assert loaded is not None
    assert np.array_equal(loaded, codes)

    # load_or_build uses cached file without needing metadata
    cached = load_or_build_semantic_ids(tmp_path, None, None, num_levels=3, codebook_size=8, vocab_size=2)
    assert np.array_equal(cached, codes)
    # Mismatched vocab_size returns None from load_semantic_ids
    assert load_semantic_ids(tmp_path, vocab_size=99) is None


def test_build_geo_semantic_ids_codebook_larger_than_items():
    rng = np.random.default_rng(3)
    V = 10
    meta = {
        "latitudes": np.concatenate([[0.0], rng.uniform(40.5, 41.0, size=V)]).astype(np.float32),
        "longitudes": np.concatenate([[0.0], rng.uniform(-74.2, -73.7, size=V)]).astype(np.float32),
    }
    titles = rng.standard_normal((V + 1, 16)).astype(np.float32)
    codes, stats = build_geo_semantic_ids(
        meta, titles, num_levels=2, codebook_size=64, n_iters=5, seed=0
    )
    assert codes.shape == (V + 1, 2)
    assert np.all(codes[0] == 0)
    assert int(codes[1:].min()) >= 1 and int(codes[1:].max()) <= 64
    assert stats["num_items"] == V
