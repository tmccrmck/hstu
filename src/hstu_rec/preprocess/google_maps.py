"""UCSD Google Local Data (Google Maps) review and business metadata preprocessing.

Streams directly from ``.json.gz`` (or uncompressed ``.json``) into compact
integer-indexed arrays so large states like New York (1.3 GB gz) and California
(3.0 GB gz) stay well within 30 GB RAM.

Maps Google Maps reviews and business metadata onto the standard ``hstu_rec``
schema:
  - ``gmap_id``                → ``parent_asin`` (item ID)
  - ``time``                   → ``timestamp`` (Unix ms normalised to Unix seconds)
  - ``rating``                 → ``rating`` (1..5 star rating)
  - ``category[0]``            → ``category_ids``
  - ``(lat, lon)`` grid cell   → ``brand_ids`` (~1 km spatial neighbourhood)
  - ``price`` (``$``..``$$$$``)→ ``price_buckets``
  - ``latitude``, ``longitude``→ ``latitudes``, ``longitudes`` (for pairwise Haversine bias)
  - ``name — categories. desc``→ ``item_titles.parquet`` (for MiniLM title embeddings)
"""
from __future__ import annotations

import array
import gzip
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

GMAPS_BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal"

# All 50 US states + District of Columbia (matches UCSD Google Local filenames)
US_STATES: tuple[str, ...] = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "District_of_Columbia", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New_Hampshire",
    "New_Jersey", "New_Mexico", "New_York", "North_Carolina", "North_Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode_Island",
    "South_Carolina", "South_Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West_Virginia", "Wisconsin", "Wyoming",
)


def resolve_google_maps_urls(
    states: list[str] | None,
    review_url: str = "",
    meta_url: str | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve Google Maps review & metadata URLs from ``states`` or explicit URLs.

    Pass ``states=["ALL"]`` to expand to all 51 US states + DC.
    """
    if states:
        expanded = list(US_STATES) if (len(states) == 1 and states[0].upper() == "ALL") else list(states)
        review_urls = [f"{GMAPS_BASE_URL}/review-{s}_10.json.gz" for s in expanded]
        meta_urls = [f"{GMAPS_BASE_URL}/meta-{s}.json.gz" for s in expanded]
        return review_urls, meta_urls
    review_urls = [review_url] if review_url else []
    meta_urls = [meta_url] if meta_url else []
    return review_urls, meta_urls


def download_gz(url: str, output_dir: str | Path) -> Path:
    """Download a ``.json.gz`` file without decompressing it to disk (cache-skip)."""
    filename_gz = Path(urlparse(url).path).name
    cache_dir = Path(output_dir) / "cache"
    gz_path = cache_dir / filename_gz

    if gz_path.exists():
        print(f"Cache hit: {gz_path}")
        return gz_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...")
    try:
        with requests.get(url, stream=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(gz_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception:
        gz_path.unlink(missing_ok=True)
        raise

    return gz_path


def _open_json_lines(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_google_maps_arrays(
    json_paths: str | Path | list[str | Path],
    min_interactions: int,
    download_cache_dir: str | Path | None = None,
    cleanup_downloads: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stream one or more Google Local ``.json`` / ``.json.gz`` files into compact NumPy arrays.

    Avoids ever materialising a Pandas DataFrame of Python strings, keeping 10M–250M
    reviews in ~17 bytes/row (~4.3 GB for all 51 US states).

    Returns:
        ``(u_np, g_np, t_np, r_np, gid_list)`` after iterative k-core filtering.
    """
    sources = [json_paths] if isinstance(json_paths, (str, Path)) else list(json_paths)
    uid_map: dict[str, int] = {}
    gid_map: dict[str, int] = {}
    n_users = 0
    gid_list: list[str] = []

    u_arr = array.array("i")
    g_arr = array.array("i")
    t_arr = array.array("q")
    r_arr = array.array("b")

    for src in sources:
        src_str = str(src)
        downloaded = src_str.startswith(("http://", "https://"))
        if downloaded:
            if download_cache_dir is None:
                raise ValueError("download_cache_dir is required when passing URLs")
            path = download_gz(src_str, download_cache_dir)
        else:
            path = Path(src)
        with _open_json_lines(path) as f:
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
                uid_s = str(uid)
                gid_s = str(gid)
                u_code = uid_map.get(uid_s)
                if u_code is None:
                    u_code = n_users
                    uid_map[uid_s] = u_code
                    n_users += 1
                g_code = gid_map.get(gid_s)
                if g_code is None:
                    g_code = len(gid_list)
                    gid_map[gid_s] = g_code
                    gid_list.append(gid_s)

                ts = int(ts_raw)
                if ts > 10**11:
                    ts //= 1000
                ts = min(max(ts, 0), 2_147_483_647)
                raw_rating = obj.get("rating")
                rating = min(max(int(round(float(raw_rating))), 0), 5) if raw_rating is not None else 0

                u_arr.append(u_code)
                g_arr.append(g_code)
                t_arr.append(ts)
                r_arr.append(rating)
        if downloaded and cleanup_downloads and path.exists():
            path.unlink()

    del uid_map, gid_map
    u_np = np.frombuffer(u_arr, dtype=np.int32).copy()
    del u_arr
    g_np = np.frombuffer(g_arr, dtype=np.int32).copy()
    del g_arr
    t_np = np.frombuffer(t_arr, dtype=np.int64).copy()
    del t_arr
    r_np = np.frombuffer(r_arr, dtype=np.int8).copy()
    del r_arr

    # Deduplicate (user, item, timestamp) across overlapping/multi-state files
    if len(u_np) > 1:
        dup_order = np.lexsort((t_np, g_np, u_np))
        u_np = u_np[dup_order]
        g_np = g_np[dup_order]
        t_np = t_np[dup_order]
        r_np = r_np[dup_order]
        del dup_order
        dedup = np.empty(len(u_np), dtype=bool)
        dedup[0] = True
        dedup[1:] = (u_np[1:] != u_np[:-1]) | (g_np[1:] != g_np[:-1]) | (t_np[1:] != t_np[:-1])
        if not dedup.all():
            u_np = u_np[dedup]
            g_np = g_np[dedup]
            t_np = t_np[dedup]
            r_np = r_np[dedup]
        del dedup

    # Fast NumPy iterative k-core filtering on int32 codes
    n_items = len(gid_list)
    while len(u_np) > 0:
        u_counts = np.bincount(u_np, minlength=n_users)
        g_counts = np.bincount(g_np, minlength=n_items)
        keep = (u_counts[u_np] >= min_interactions) & (g_counts[g_np] >= min_interactions)
        if keep.all():
            break
        u_np = u_np[keep]
        g_np = g_np[keep]
        t_np = t_np[keep]
        r_np = r_np[keep]

    return u_np, g_np, t_np, r_np, gid_list


def load_google_maps_reviews(
    json_path: str | Path,
    min_interactions: int,
) -> pd.DataFrame:
    """Load a Google Local review file into a filtered DataFrame (convenience wrapper)."""
    u_np, g_np, t_np, r_np, gid_list = load_google_maps_arrays(json_path, min_interactions)
    gid_arr = np.asarray(gid_list, dtype=object)
    return pd.DataFrame({
        "user_id": u_np.astype(str).astype(object),
        "parent_asin": gid_arr[g_np],
        "timestamp": t_np,
        "rating": r_np.astype(np.int64),
    })


def _parse_gmaps_price(raw) -> int:
    """Map Google Maps price tier ('$', '$$', '$$$', '$$$$') to bucket 1..4; 0 = missing."""
    if not raw or not isinstance(raw, str):
        return 0
    s = raw.strip()
    if not s:
        return 0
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


_MISC_KEYS = (
    "Atmosphere",
    "Popular for",
    "Offerings",
    "Highlights",
    "Crowd",
    "Dining options",
)


def _format_misc_tags(misc, max_tags: int = 8) -> str:
    """Extract concise vibe/occasion tags from Google Maps MISC dict."""
    if not isinstance(misc, dict):
        return ""
    tags: list[str] = []
    for key in _MISC_KEYS:
        vals = misc.get(key)
        if isinstance(vals, list):
            for v in vals:
                s = str(v).strip()
                if s and s not in tags:
                    tags.append(s)
                    if len(tags) >= max_tags:
                        return ", ".join(tags)
    return ", ".join(tags)


def _build_geo_neighbors(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    k: int = 64,
) -> np.ndarray:
    """For each POI with valid coordinates, find its ``k`` geographically nearest POIs.

    Uses ``scipy.spatial.cKDTree`` on 3D unit-sphere coordinates (exact chord
    distance == monotonic with Haversine distance) with a pure-NumPy fallback
    for tiny test datasets. Returns ``(vocab_size + 1, k)`` int32 array (0 = missing).
    """
    n = len(latitudes)
    neighbors = np.zeros((n, k), dtype=np.int32)
    valid_idx = np.flatnonzero((latitudes != 0.0) | (longitudes != 0.0))
    if len(valid_idx) <= 1:
        return neighbors

    lat_r = np.deg2rad(latitudes[valid_idx].astype(np.float64))
    lon_r = np.deg2rad(longitudes[valid_idx].astype(np.float64))
    pts = np.stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
        axis=1,
    )
    n_valid = len(valid_idx)
    k_out = min(k, n_valid - 1)
    k_query = k_out + 1

    def _fill_chunk(start: int, chunk_idx: np.ndarray) -> None:
        if chunk_idx.ndim == 1:
            chunk_idx = chunk_idx[:, None]
        rows = np.arange(start, start + len(chunk_idx), dtype=chunk_idx.dtype)[:, None]
        # Exclude self explicitly (handles coincident POIs with distance-0 ties)
        not_self = chunk_idx != rows
        # If self wasn't in the returned k_query entries, drop the last column
        has_self = ~np.all(not_self, axis=1)
        out_local = np.empty((len(chunk_idx), k_out), dtype=np.int32)
        if np.any(has_self):
            hs_rows = chunk_idx[has_self]
            hs_mask = not_self[has_self]
            out_local[has_self] = hs_rows[hs_mask].reshape(-1, k_out)
        if np.any(~has_self):
            out_local[~has_self] = chunk_idx[~has_self, :k_out]
        nbr_ids = valid_idx[out_local].astype(np.int32)
        neighbors[valid_idx[start : start + len(chunk_idx)], :k_out] = nbr_ids

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        chunk_size = 200_000
        for start in range(0, n_valid, chunk_size):
            _, chunk_idx = tree.query(pts[start : start + chunk_size], k=k_query, workers=-1)
            _fill_chunk(start, chunk_idx)
    except ImportError:
        dists = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
        idx = np.argsort(dists, axis=1)[:, :k_query]
        _fill_chunk(0, idx)

    return neighbors


def write_google_maps_metadata(
    meta_json_paths: str | Path | list[str | Path],
    output_dir: str | Path,
    grid_deg: float = 0.01,
    max_cells: int = 65536,
    download_cache_dir: str | Path | None = None,
    cleanup_downloads: bool = False,
) -> dict[str, int]:
    """Build ``item_metadata.npz`` (including lat/lon + KD-tree neighbors) and ``item_titles.parquet``."""
    sources = (
        [meta_json_paths]
        if isinstance(meta_json_paths, (str, Path))
        else list(meta_json_paths)
    )
    out = Path(output_dir)
    item_df = pd.read_parquet(out / "item_map.parquet")
    gid_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    vocab_size = int((out / "vocab_size.txt").read_text().strip())

    raw_records: dict[int, tuple[str, str, str, int, float, float]] = {}
    for src in sources:
        src_str = str(src)
        downloaded = src_str.startswith(("http://", "https://"))
        if downloaded:
            if download_cache_dir is None:
                raise ValueError("download_cache_dir is required when passing URLs")
            meta_path = download_gz(src_str, download_cache_dir)
        else:
            meta_path = Path(src)
        with _open_json_lines(meta_path) as f:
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
                raw_lat = obj.get("latitude")
                raw_lon = obj.get("longitude")
                lat_f = lon_f = 0.0
                if raw_lat is not None and raw_lon is not None:
                    try:
                        la = float(raw_lat)
                        lo = float(raw_lon)
                        if np.isfinite(la) and np.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
                            lat_f, lon_f = la, lo
                    except (TypeError, ValueError):
                        pass
                cell = _geo_cell(lat_f, lon_f, grid_deg=grid_deg) if (lat_f != 0.0 or lon_f != 0.0) else ""
                price_bucket = _parse_gmaps_price(obj.get("price"))

                name = str(obj.get("name") or "").strip()
                desc = str(obj.get("description") or "").strip()
                cat_str = ", ".join(cats[:3])
                meta_bits = []
                avg_r = obj.get("avg_rating")
                avg_r_f = 0.0
                if avg_r is not None:
                    try:
                        val = float(avg_r)
                        if np.isfinite(val) and 0.0 <= val <= 5.0:
                            avg_r_f = val
                            meta_bits.append(f"{val:.1f} stars")
                    except (TypeError, ValueError):
                        pass
                num_rev = obj.get("num_of_reviews")
                num_rev_f = 0.0
                if num_rev is not None:
                    try:
                        val = float(num_rev)
                        if np.isfinite(val) and val >= 0.0:
                            num_rev_f = val
                    except (TypeError, ValueError):
                        pass
                if price_bucket > 0:
                    meta_bits.append("$" * price_bucket)
                misc_str = _format_misc_tags(obj.get("MISC"))

                parts = [p for p in (name, cat_str) if p]
                rich_title = " — ".join(parts)
                if meta_bits:
                    rich_title = (
                        f"{rich_title} ({', '.join(meta_bits)})"
                        if rich_title
                        else ", ".join(meta_bits)
                    )
                if misc_str:
                    rich_title = f"{rich_title}. {misc_str}" if rich_title else misc_str
                if desc:
                    rich_title = f"{rich_title}. {desc}" if rich_title else desc

                raw_records[item_id] = (
                    cats[:3], cell, rich_title, price_bucket, lat_f, lon_f, avg_r_f, num_rev_f
                )
        if downloaded and cleanup_downloads and meta_path.exists():
            meta_path.unlink()

    cat_counts: dict[str, int] = {}
    cell_counts: dict[str, int] = {}
    for top_cats, cell, _title, _price, _lat, _lon, _ar, _nr in raw_records.values():
        for c in top_cats:
            if c:
                cat_counts[c] = cat_counts.get(c, 0) + 1
        if cell:
            cell_counts[cell] = cell_counts.get(cell, 0) + 1

    categories = sorted(cat_counts.keys())
    cat_to_id = {c: idx + 1 for idx, c in enumerate(categories)}

    top_cells = sorted(cell_counts.keys(), key=lambda c: (-cell_counts[c], c))[:max_cells]
    cell_to_id = {c: idx + 1 for idx, c in enumerate(top_cells)}

    category_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    multi_category_ids = np.zeros((vocab_size + 1, 3), dtype=np.int32)
    brand_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    price_buckets = np.zeros(vocab_size + 1, dtype=np.int32)
    latitudes = np.zeros(vocab_size + 1, dtype=np.float32)
    longitudes = np.zeros(vocab_size + 1, dtype=np.float32)
    avg_ratings = np.zeros(vocab_size + 1, dtype=np.float32)
    num_reviews = np.zeros(vocab_size + 1, dtype=np.float32)

    title_rows = []
    id_to_gid = {int(v): k for k, v in gid_to_id.items()}
    for item_id, (top_cats, cell, rich_title, price_bucket, lat_f, lon_f, avg_r_f, num_rev_f) in raw_records.items():
        if top_cats:
            category_ids[item_id] = cat_to_id.get(top_cats[0], 0)
            for j, c in enumerate(top_cats[:3]):
                multi_category_ids[item_id, j] = cat_to_id.get(c, 0)
        brand_ids[item_id] = cell_to_id.get(cell, 0)
        price_buckets[item_id] = price_bucket
        latitudes[item_id] = lat_f
        longitudes[item_id] = lon_f
        avg_ratings[item_id] = avg_r_f
        num_reviews[item_id] = num_rev_f
        title_rows.append({
            "item_id": item_id,
            "parent_asin": id_to_gid[item_id],
            "title": rich_title,
        })

    num_categories = len(cat_to_id) + 1
    num_brands = len(cell_to_id) + 1
    geo_neighbors = _build_geo_neighbors(latitudes, longitudes, k=64)

    np.savez(
        out / "item_metadata.npz",
        category_ids=category_ids,
        multi_category_ids=multi_category_ids,
        brand_ids=brand_ids,
        price_buckets=price_buckets,
        latitudes=latitudes,
        longitudes=longitudes,
        avg_ratings=avg_ratings,
        num_reviews=num_reviews,
        geo_neighbors=geo_neighbors,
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
