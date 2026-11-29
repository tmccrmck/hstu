"""Fast unit tests for Google Maps (UCSD Google Local) preprocessing."""
import json
from pathlib import Path

import pandas as pd

from hstu_rec.dataset import load_config
from hstu_rec.preprocess.google_maps import (
    _geo_cell,
    _parse_gmaps_price,
    load_google_maps_reviews,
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
