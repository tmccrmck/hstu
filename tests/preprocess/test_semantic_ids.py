"""Unit tests for geographic-aware Residual K-Means Semantic IDs."""
from __future__ import annotations

import numpy as np

from hstu_rec.preprocess.semantic_ids import (
    audit_semantic_ids,
    build_geo_semantic_ids,
    format_semantic_id_audit,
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


def test_audit_semantic_ids_entropy_collisions_and_transitions():
    # 8 items across K=4 codebook:
    #   items 1..2 -> (1, 1), items 3..4 -> (2, 2), items 5..6 -> (3, 3), items 7..8 -> (4, 4)
    # Perfectly uniform L1/L2 (entropy_norm == 1.0), 100% collision rate (every bucket has size 2)
    codes = np.array(
        [[0, 0], [1, 1], [1, 1], [2, 2], [2, 2], [3, 3], [3, 3], [4, 4], [4, 4]],
        dtype=np.int32,
    )
    # Users always transition within the same bucket -> match=1.0, random=0.25, lift=4.0x
    prev_ids = np.array([1, 3, 5, 7], dtype=np.int32)
    next_ids = np.array([2, 4, 6, 8], dtype=np.int32)
    report = audit_semantic_ids(codes, codebook_size=4, prev_ids=prev_ids, next_ids=next_ids)

    assert len(report["levels"]) == 2
    assert report["levels"][0]["utilization"] == 1.0
    assert abs(report["levels"][0]["entropy_norm"] - 1.0) < 1e-6
    col = report["collisions"]
    assert col["num_items"] == 8
    assert col["unique_tuples"] == 4
    assert col["collision_rate"] == 1.0
    assert col["max_bucket"] == 2
    assert len(report["transitions"]) == 2
    assert abs(report["transitions"][0]["match_rate"] - 1.0) < 1e-6
    assert abs(report["transitions"][0]["random_rate"] - 0.25) < 1e-6
    assert abs(report["transitions"][0]["lift"] - 4.0) < 1e-6

    text = format_semantic_id_audit(report)
    assert "collision_rate=100.0%" in text
    assert "H/log2(K)=1.000" in text
    assert "lift=   4.0x" in text


def test_audit_semantic_ids_detects_soft_collapse():
    # K=4, all 4 codes used (utilization=100%), but 97/100 items pile into code 1 -> low entropy
    codes = np.zeros((101, 2), dtype=np.int32)
    codes[1:98, 0] = 1
    codes[98, 0] = 2
    codes[99, 0] = 3
    codes[100, 0] = 4
    codes[1:, 1] = 1
    report = audit_semantic_ids(codes, codebook_size=4)
    assert report["levels"][0]["utilization"] == 1.0
    assert report["levels"][0]["entropy_norm"] < 0.2
    assert report["collisions"]["max_bucket"] == 97
