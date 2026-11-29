"""MovieLens-1M and MovieLens-20M download, filtering, and metadata preprocessing.

Produces the exact same DataFrame schema (``[user_id, parent_asin, timestamp, rating]``)
and metadata files (``item_metadata.npz``, ``item_titles.parquet``) as the Amazon
Reviews 2023 pipeline so downstream TFRecord writing, training, evaluation, and
recommendation work unchanged.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def download_movielens(url: str, output_dir: str | Path) -> Path:
    """Download and unzip a MovieLens archive (ml-1m.zip or ml-20m.zip).

    Skips download if the extracted folder already exists under ``output_dir/cache/``.
    """
    filename_zip = Path(urlparse(url).path).name
    stem = filename_zip.removesuffix(".zip")
    cache_dir = Path(output_dir) / "cache"
    extract_dir = cache_dir / stem

    if extract_dir.exists() and any(extract_dir.iterdir()):
        print(f"Cache hit: {extract_dir}")
        return extract_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / filename_zip

    print(f"Downloading {url} ...")
    try:
        with requests.get(url, stream=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception:
        zip_path.unlink(missing_ok=True)
        raise

    print(f"Extracting to {cache_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache_dir)
    finally:
        zip_path.unlink(missing_ok=True)

    return extract_dir


def load_movielens_reviews(
    extract_dir: str | Path,
    fmt: str,
    min_interactions: int,
) -> pd.DataFrame:
    """Load MovieLens ratings and apply iterative k-core filtering.

    Args:
        extract_dir: Directory containing ``ratings.dat`` (ml-1m) or ``ratings.csv`` (ml-20m).
        fmt: ``"movielens_1m"`` or ``"movielens_20m"``.
        min_interactions: Minimum interactions per user and per movie.

    Returns:
        DataFrame with columns ``[user_id, parent_asin, timestamp, rating]``.
    """
    base = Path(extract_dir)
    if fmt == "movielens_1m":
        df = pd.read_csv(
            base / "ratings.dat",
            sep="::",
            engine="python",
            names=["user_id", "parent_asin", "rating", "timestamp"],
            dtype={"user_id": str, "parent_asin": str, "rating": float, "timestamp": "int64"},
        )
    elif fmt == "movielens_20m":
        df = pd.read_csv(
            base / "ratings.csv",
            usecols=["userId", "movieId", "rating", "timestamp"],
            dtype={"userId": str, "movieId": str, "rating": float, "timestamp": "int64"},
        ).rename(columns={"userId": "user_id", "movieId": "parent_asin"})
    else:
        raise ValueError(f"Unsupported MovieLens format: {fmt}")

    df["rating"] = df["rating"].round().clip(0, 5).astype("int64")
    df = df[["user_id", "parent_asin", "timestamp", "rating"]]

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


def _extract_decade_bucket(title: str) -> int:
    """Map release year in title (e.g. '(1995)') to decade bucket 1..15; 0 = unknown."""
    m = _YEAR_RE.search(title.strip())
    if not m:
        return 0
    year = int(m.group(1))
    decade = (year - 1900) // 10 + 1
    return min(max(decade, 1), 15)


def write_movielens_metadata(
    extract_dir: str | Path,
    fmt: str,
    output_dir: str | Path,
) -> dict[str, int]:
    """Build ``item_metadata.npz`` and ``item_titles.parquet`` for MovieLens.

    Maps:
      - ``category_ids``: primary genre
      - ``brand_ids``:    full sorted genre-combo (or secondary genre)
      - ``price_buckets``: release decade bucket (1..15, 0 = unknown)
    And writes ``"Title [Genres]"`` to ``item_titles.parquet`` so pretrained
    title embeddings capture both the movie title and its genres.
    """
    base = Path(extract_dir)
    out = Path(output_dir)
    item_df = pd.read_parquet(out / "item_map.parquet")
    asin_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    vocab_size = int((out / "vocab_size.txt").read_text().strip())

    if fmt == "movielens_1m":
        mdf = pd.read_csv(
            base / "movies.dat",
            sep="::",
            engine="python",
            encoding="latin-1",
            names=["movieId", "title", "genres"],
            dtype=str,
        )
    elif fmt == "movielens_20m":
        mdf = pd.read_csv(base / "movies.csv", dtype=str)
    else:
        raise ValueError(f"Unsupported MovieLens format: {fmt}")

    raw_records: dict[int, tuple[str, str, str, int]] = {}
    for row in mdf.itertuples(index=False):
        mid = str(row.movieId)
        if mid not in asin_to_id:
            continue
        item_id = int(asin_to_id[mid])
        title = str(row.title or "").strip()
        genres_str = str(row.genres or "").strip()
        genres = [g for g in genres_str.split("|") if g and g != "(no genres listed)"]
        primary_genre = genres[0] if genres else ""
        genre_combo = "|".join(sorted(genres)) if genres else ""
        decade = _extract_decade_bucket(title)
        rich_title = f"{title} [{', '.join(genres)}]" if genres else title
        raw_records[item_id] = (primary_genre, genre_combo, rich_title, decade)

    primary_vocab = sorted({r[0] for r in raw_records.values() if r[0]})
    combo_vocab = sorted({r[1] for r in raw_records.values() if r[1]})
    cat_to_id = {g: idx + 1 for idx, g in enumerate(primary_vocab)}
    brand_to_id = {c: idx + 1 for idx, c in enumerate(combo_vocab)}

    category_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    brand_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    price_buckets = np.zeros(vocab_size + 1, dtype=np.int32)

    title_rows = []
    id_to_asin = {int(v): k for k, v in asin_to_id.items()}
    for item_id, (cat, combo, rich_title, decade) in raw_records.items():
        category_ids[item_id] = cat_to_id.get(cat, 0)
        brand_ids[item_id] = brand_to_id.get(combo, 0)
        price_buckets[item_id] = decade
        title_rows.append({
            "item_id": item_id,
            "parent_asin": id_to_asin[item_id],
            "title": rich_title,
        })

    num_categories = len(cat_to_id) + 1
    num_brands = len(brand_to_id) + 1

    np.savez(
        out / "item_metadata.npz",
        category_ids=category_ids,
        brand_ids=brand_ids,
        price_buckets=price_buckets,
        num_categories=np.int32(num_categories),
        num_brands=np.int32(num_brands),
        num_price_buckets=np.int32(16),
    )

    pd.DataFrame(title_rows, columns=["item_id", "parent_asin", "title"]).to_parquet(
        out / "item_titles.parquet", index=False
    )

    return {
        "matched": len(raw_records),
        "vocab_size": vocab_size,
        "num_categories": num_categories,
        "num_brands": num_brands,
    }
