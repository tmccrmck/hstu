"""UCSD Google Local Data (Google Maps) review and business metadata preprocessing.

Maps Google Maps reviews and business metadata onto the standard ``hstu_rec``
schema so TFRecord writing, training, evaluation, and ``uv run recommend``
work out of the box:
  - ``gmap_id``   → ``parent_asin`` (item ID)
  - ``time``      → ``timestamp`` (Unix ms normalised to Unix seconds)
  - ``rating``    → ``rating`` (1..5 star rating)
  - ``category[0]``            → ``category_ids``
  - ``(lat, lon)`` grid cell   → ``brand_ids`` (~1 km spatial neighbourhood)
  - ``price`` (``$``..``$$$$``)→ ``price_buckets``
  - ``name — categories. desc``→ ``item_titles.parquet`` (for MiniLM title embeddings)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_google_maps_reviews(
    json_path: str | Path,
    min_interactions: int,
) -> pd.DataFrame:
    """Load a Google Local review JSONL file and apply iterative k-core filtering.

    Returns:
        DataFrame with columns ``[user_id, parent_asin, timestamp, rating]``.
    """
    rows = []
    with open(json_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            uid = obj.get("user_id")
            gid = obj.get("gmap_id")
            ts_raw = obj.get("time")
            if not uid or not gid or ts_raw is None:
                continue
            ts = int(ts_raw)
            if ts > 10**11:
                ts //= 1000
            raw_rating = obj.get("rating")
            rating = min(max(int(round(float(raw_rating))), 0), 5) if raw_rating is not None else 0
            rows.append({
                "user_id": str(uid),
                "parent_asin": str(gid),
                "timestamp": ts,
                "rating": rating,
            })

    df = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp", "rating"])
    df = df.astype({"user_id": object, "parent_asin": object, "timestamp": "int64", "rating": "int64"})

    while True:
        user_counts = df["user_id"].value_counts()
        item_counts = df["parent_asin"].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        valid_items = item_counts[item_counts >= min_interactions].index
        filtered = df[
            df["user_id"].isin(valid_users) & df["parent_asin"].isin(valid_items)
        ]
        if len(filtered) == len(df):
            break
        df = filtered.reset_index(drop=True)

    return df


def _parse_gmaps_price(raw) -> int:
    """Map Google Maps price tier ('$', '$$', '$$$', '$$$$') to bucket 1..4; 0 = missing."""
    if not raw or not isinstance(raw, str):
        return 0
    s = raw.strip()
    if not s:
        return 0
    # Count currency symbols (handles '$', '$$', '₩₩', etc.)
    return min(max(len(s), 1), 4)


def _geo_cell(lat, lon, grid_deg: float = 0.01) -> str:
    """Quantise (latitude, longitude) into a ~1 km grid cell key."""
    if lat is None or lon is None:
        return ""
    try:
        la = int(round(float(lat) / grid_deg))
        lo = int(round(float(lon) / grid_deg))
        return f"{la}:{lo}"
    except (TypeError, ValueError):
        return ""


def write_google_maps_metadata(
    meta_json_path: str | Path,
    output_dir: str | Path,
    grid_deg: float = 0.01,
    max_cells: int = 4096,
) -> dict[str, int]:
    """Build ``item_metadata.npz`` and ``item_titles.parquet`` from Google Maps metadata."""
    out = Path(output_dir)
    item_df = pd.read_parquet(out / "item_map.parquet")
    gid_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    vocab_size = int((out / "vocab_size.txt").read_text().strip())

    raw_records: dict[int, tuple[str, str, str, int]] = {}
    with open(meta_json_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            gid = obj.get("gmap_id")
            if gid not in gid_to_id:
                continue
            item_id = int(gid_to_id[gid])
            cats = obj.get("category") or []
            if isinstance(cats, str):
                cats = [cats]
            cats = [str(c).strip() for c in cats if c]
            primary_cat = cats[0] if cats else ""
            cell = _geo_cell(obj.get("latitude"), obj.get("longitude"), grid_deg=grid_deg)
            price_bucket = _parse_gmaps_price(obj.get("price"))

            name = str(obj.get("name") or "").strip()
            desc = str(obj.get("description") or "").strip()
            cat_str = ", ".join(cats[:3])
            parts = [p for p in (name, cat_str) if p]
            rich_title = " — ".join(parts)
            if desc:
                rich_title = f"{rich_title}. {desc}" if rich_title else desc

            raw_records[item_id] = (primary_cat, cell, rich_title, price_bucket)

    cat_counts: dict[str, int] = {}
    cell_counts: dict[str, int] = {}
    for cat, cell, _title, _price in raw_records.values():
        if cat:
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if cell:
            cell_counts[cell] = cell_counts.get(cell, 0) + 1

    categories = sorted(cat_counts.keys())
    cat_to_id = {c: idx + 1 for idx, c in enumerate(categories)}

    top_cells = sorted(cell_counts.keys(), key=lambda c: (-cell_counts[c], c))[:max_cells]
    cell_to_id = {c: idx + 1 for idx, c in enumerate(top_cells)}

    category_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    brand_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    price_buckets = np.zeros(vocab_size + 1, dtype=np.int32)

    title_rows = []
    id_to_gid = {int(v): k for k, v in gid_to_id.items()}
    for item_id, (cat, cell, rich_title, price_bucket) in raw_records.items():
        category_ids[item_id] = cat_to_id.get(cat, 0)
        brand_ids[item_id] = cell_to_id.get(cell, 0)
        price_buckets[item_id] = price_bucket
        title_rows.append({
            "item_id": item_id,
            "parent_asin": id_to_gid[item_id],
            "title": rich_title,
        })

    num_categories = len(cat_to_id) + 1
    num_brands = len(cell_to_id) + 1

    np.savez(
        out / "item_metadata.npz",
        category_ids=category_ids,
        brand_ids=brand_ids,
        price_buckets=price_buckets,
        num_categories=np.int32(num_categories),
        num_brands=np.int32(num_brands),
        num_price_buckets=np.int32(8),
    )

    pd.DataFrame(title_rows, columns=["item_id", "parent_asin", "title"]).to_parquet(
        out / "item_titles.parquet", index=False
    )

    return {
        "matched": len(raw_records),
        "vocab_size": vocab_size,
        "num_categories": num_categories,
        "num_geo_cells": num_brands,
    }
