"""Fast unit tests for Google Maps (UCSD Google Local) preprocessing."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hstu_rec.dataset import load_config
from hstu_rec.preprocess.google_maps import (
    US_STATES,
    _geo_cell,
    _parse_gmaps_price,
    load_google_maps_arrays,
    load_google_maps_reviews,
    resolve_google_maps_urls,
    write_google_maps_metadata,
)
from hstu_rec.preprocess.metadata import load_item_metadata


def test_parse_gmaps_price():
    assert _parse_gmaps_price(None) == 0
    assert _parse_gmaps_price("$") == 1
    assert _parse_gmaps_price("$$$") == 3
    assert _parse_gmaps_price("$$$$$") == 4


def test_geo_cell():
    assert _geo_cell(None, -77.0) == ""
    assert _geo_cell(38.892, -77.019) == _geo_cell(38.894, -77.021)
    assert _geo_cell(38.892, -77.019) != _geo_cell(39.100, -77.019)


def test_load_google_maps_reviews_and_metadata(tmp_path):
    reviews = []
    for u in range(5):
        for p in range(5):
            reviews.append({
                "user_id": f"u{u}",
                "gmap_id": f"0xabc:{p}",
                "time": 1_551_000_000_000 + p * 1000,
                "rating": (p % 5) + 1,
            })
    reviews.append({"user_id": "sparse", "gmap_id": "0xabc:0", "time": 1_551_000_000_000, "rating": 5})

    rev_path = tmp_path / "reviews.json"
    rev_path.write_text("\n".join(json.dumps(r) for r in reviews) + "\n")

    df = load_google_maps_reviews(rev_path, min_interactions=5)
    assert list(df.columns) == ["user_id", "parent_asin", "timestamp", "rating"]
    assert "sparse" not in df["user_id"].values
    assert len(df) == 25
    assert df["timestamp"].max() < 2**31 - 1

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pd.DataFrame({
        "parent_asin": [f"0xabc:{p}" for p in range(5)],
        "item_id": [1, 2, 3, 4, 5],
    }).to_parquet(out_dir / "item_map.parquet", index=False)
    (out_dir / "vocab_size.txt").write_text("5")

    meta_rows = [
        {
            "gmap_id": "0xabc:0",
            "name": "Cascade Cafe",
            "category": ["American restaurant", "Cafe"],
            "description": "Casual fare at the National Gallery.",
            "latitude": 38.892,
            "longitude": -77.019,
            "price": "$$",
            "avg_rating": 4.5,
            "MISC": {"Atmosphere": ["Casual"], "Popular for": ["Lunch"]},
        },
        {
            "gmap_id": "0xabc:1",
            "name": "Joseph's Barbershop",
            "category": ["Barber shop"],
            "description": None,
            "latitude": 38.925,
            "longitude": -77.023,
            "price": None,
        },
    ]
    meta_path = tmp_path / "meta.json"
    meta_path.write_text("\n".join(json.dumps(m) for m in meta_rows) + "\n")

    stats = write_google_maps_metadata(meta_path, out_dir)
    assert stats["matched"] == 2
    meta = load_item_metadata(out_dir)
    assert meta["category_ids"].shape == (6,)
    assert meta["price_buckets"][1] == 2
    assert meta["price_buckets"][2] == 0
    assert meta["brand_ids"][1] != meta["brand_ids"][2]
    assert "geo_neighbors" in meta
    assert meta["geo_neighbors"].shape == (6, 64)
    # Item 1's nearest valid neighbor must be item 2 (and vice versa)
    assert meta["geo_neighbors"][1, 0] == 2
    assert meta["geo_neighbors"][2, 0] == 1

    titles = pd.read_parquet(out_dir / "item_titles.parquet")
    assert any(
        "Cascade Cafe" in t and "4.5 stars" in t and "Casual" in t and "National Gallery" in t
        for t in titles["title"]
    )


def test_gmaps_dc_config_loads():
    cfg = load_config(Path(__file__).parent.parent.parent / "configs" / "gmaps_dc.yaml")
    assert cfg.dataset.format == "google_maps"
    assert "District_of_Columbia" in cfg.dataset.review_url
    assert cfg.model.use_title_embeddings is True


def test_gmaps_ny_config_loads():
    cfg = load_config(Path(__file__).parent.parent.parent / "configs" / "gmaps_ny.yaml")
    assert cfg.dataset.format == "google_maps"
    assert "New_York" in cfg.dataset.review_url
    assert cfg.model.use_spatial_bias is True
    assert cfg.model.use_periodic_time is True
    assert cfg.model.use_title_embeddings is True


def test_resolve_google_maps_urls_all_51_states():
    rev_urls, meta_urls = resolve_google_maps_urls(["ALL"])
    assert len(US_STATES) == 51
    assert len(rev_urls) == 51
    assert len(meta_urls) == 51
    assert any("review-New_York_10.json.gz" in u for u in rev_urls)
    assert any("meta-California.json.gz" in u for u in meta_urls)


def test_multistate_arrays_and_configs_load(tmp_path):
    # Two separate state files merged in a single streaming pass
    s1 = tmp_path / "state1.json"
    s2 = tmp_path / "state2.json"
    rows1 = [
        {"user_id": f"u{u}", "gmap_id": f"0x1:{p}", "time": 1_551_000_000_000 + p * 1000, "rating": 5}
        for u in range(5) for p in range(3)
    ]
    rows2 = [
        {"user_id": f"u{u}", "gmap_id": f"0x2:{p}", "time": 1_551_000_010_000 + p * 1000, "rating": 4}
        for u in range(5) for p in range(2)
    ]
    s1.write_text("\n".join(json.dumps(r) for r in rows1) + "\n")
    s2.write_text("\n".join(json.dumps(r) for r in rows2) + "\n")

    # Each user has 3 + 2 = 5 interactions across the 2 states → all survive 5-core
    u_np, g_np, t_np, r_np, gid_list = load_google_maps_arrays([s1, s2], min_interactions=5)
    assert len(u_np) == 25
    assert len(gid_list) == 5

    root = Path(__file__).parent.parent.parent / "configs"
    us_cfg = load_config(root / "gmaps_us.yaml")
    ne_cfg = load_config(root / "gmaps_northeast.yaml")
    assert us_cfg.dataset.states == ["ALL"]
    assert us_cfg.dataset.num_train_shards == 64
    assert len(ne_cfg.dataset.states) == 6


def test_build_geo_neighbors_excludes_self_on_coincident_pois():
    from hstu_rec.preprocess.google_maps import _build_geo_neighbors

    # 4 POIs sharing the exact same (lat, lon) (e.g. mall/food court) + 1 nearby
    lats = np.array([0.0, 40.75, 40.75, 40.75, 40.75, 40.76], dtype=np.float32)
    lons = np.array([0.0, -73.99, -73.99, -73.99, -73.99, -73.99], dtype=np.float32)
    nbrs = _build_geo_neighbors(lats, lons, k=3)
    assert nbrs.shape == (6, 3)
    assert np.all(nbrs[0] == 0)
    for item_id in range(1, 6):
        assert item_id not in nbrs[item_id], f"POI {item_id} included itself in {nbrs[item_id]}"
        assert np.all(nbrs[item_id] > 0)


def test_malformed_coords_and_duplicate_reviews_handled(tmp_path):
    # Cross-state duplicate reviews should be deduplicated before k-core
    f1 = tmp_path / "r1.json"
    f2 = tmp_path / "r2.json"
    rows = [
        {"user_id": f"u{u}", "gmap_id": f"0x1:{p}", "time": 1_600_000_000_000 + p * 1000, "rating": 5}
        for u in range(3) for p in range(3)
    ]
    f1.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    f2.write_text("\n".join(json.dumps(r) for r in rows) + "\n")  # exact duplicates
    u_np, g_np, t_np, r_np, gid_list = load_google_maps_arrays([f1, f2], min_interactions=3)
    assert len(u_np) == 9  # 9 unique rows, not 18

    # Malformed / NaN / out-of-range coordinates should safely default to (0.0, 0.0)
    pd.DataFrame({"parent_asin": ["0x1:0", "0x1:1", "0x1:2"], "item_id": [1, 2, 3]}).to_parquet(
        tmp_path / "item_map.parquet", index=False
    )
    (tmp_path / "vocab_size.txt").write_text("3")
    meta_path = tmp_path / "meta.json"
    meta_rows = [
        {"gmap_id": "0x1:0", "name": "Good", "latitude": 40.71, "longitude": -74.00},
        {"gmap_id": "0x1:1", "name": "BadStr", "latitude": "N/A", "longitude": -74.00},
        {"gmap_id": "0x1:2", "name": "OutOfRange", "latitude": 999.0, "longitude": float("nan")},
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n")
    write_google_maps_metadata(meta_path, tmp_path)
    meta = load_item_metadata(tmp_path)
    assert np.all(np.isfinite(meta["latitudes"]))
    assert np.all(np.isfinite(meta["longitudes"]))
    assert np.isclose(meta["latitudes"][1], 40.71)
    assert meta["latitudes"][2] == 0.0 and meta["longitudes"][2] == 0.0
    assert meta["latitudes"][3] == 0.0 and meta["longitudes"][3] == 0.0
