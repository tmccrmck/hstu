"""Item metadata preprocessing for Amazon Reviews 2023.

Parses ``meta_<Category>.jsonl`` for items present in ``item_map.parquet``,
extracts categorical/bucketed features (``main_category``, ``store``/brand,
``price``), and writes:
  - ``item_metadata.npz``: aligned ``(vocab_size + 1,)`` int32 arrays for
    fast GPU lookup inside ``ItemMetadataFusion``
  - ``item_titles.parquet``: ``[item_id, parent_asin, title]`` for human-readable
    output in ``uv run recommend``
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# 0 = missing/unknown, 1..NUM_PRICE_BUCKETS-1 = log-spaced price buckets
NUM_PRICE_BUCKETS = 16


def _parse_price(raw) -> float | None:
    """Parse Amazon metadata price field (float, int, or '$29.99' string)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val > 0 else None
    if isinstance(raw, str):
        cleaned = raw.strip().lstrip("$").replace(",", "")
        if not cleaned or cleaned.lower() in {"none", "nan", "—", "-"}:
            return None
        try:
            val = float(cleaned)
            return val if math.isfinite(val) and val > 0 else None
        except ValueError:
            return None
    return None


def _price_to_bucket(price: float | None, num_buckets: int = NUM_PRICE_BUCKETS) -> int:
    """Map positive price to bucket 1..num_buckets-1 via log2; 0 = missing."""
    if price is None or price <= 0:
        return 0
    # log2(1 + price) spans ~0..12 for $0..$4095
    bucket = int(math.log2(1.0 + price)) + 1
    return min(max(bucket, 1), num_buckets - 1)


def write_item_metadata(
    meta_jsonl_path: str | Path,
    output_dir: str | Path,
    max_brands: int = 4096,
) -> dict[str, int]:
    """Build ``item_metadata.npz`` and ``item_titles.parquet`` aligned to ``item_map.parquet``.

    Args:
        meta_jsonl_path: Path to decompressed ``meta_*.jsonl`` file.
        output_dir: Directory containing ``item_map.parquet`` and ``vocab_size.txt``.
        max_brands: Maximum number of distinct brands/stores to keep (rest map to 0).

    Returns:
        Summary dict with ``matched``, ``vocab_size``, ``num_categories``, ``num_brands``.
    """
    out = Path(output_dir)
    item_df = pd.read_parquet(out / "item_map.parquet")
    asin_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    vocab_size = int((out / "vocab_size.txt").read_text().strip())

    raw_records: dict[int, tuple[str, str, str, float | None]] = {}
    with open(meta_jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            asin = obj.get("parent_asin")
            if asin not in asin_to_id:
                continue
            item_id = int(asin_to_id[asin])
            cat = str(obj.get("main_category") or "").strip()
            brand = str(obj.get("store") or "").strip()
            title = str(obj.get("title") or "").strip()
            price = _parse_price(obj.get("price"))
            raw_records[item_id] = (cat, brand, title, price)

    # Build deterministic vocabularies (0 = unknown/padding)
    cat_counts: dict[str, int] = {}
    brand_counts: dict[str, int] = {}
    for cat, brand, _title, _price in raw_records.values():
        if cat:
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if brand:
            brand_counts[brand] = brand_counts.get(brand, 0) + 1

    categories = sorted(cat_counts.keys())
    cat_to_id = {c: idx + 1 for idx, c in enumerate(categories)}

    top_brands = sorted(brand_counts.keys(), key=lambda b: (-brand_counts[b], b))[:max_brands]
    brand_to_id = {b: idx + 1 for idx, b in enumerate(top_brands)}

    category_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    brand_ids = np.zeros(vocab_size + 1, dtype=np.int32)
    price_buckets = np.zeros(vocab_size + 1, dtype=np.int32)

    title_rows = []
    id_to_asin = {int(v): k for k, v in asin_to_id.items()}
    for item_id, (cat, brand, title, price) in raw_records.items():
        category_ids[item_id] = cat_to_id.get(cat, 0)
        brand_ids[item_id] = brand_to_id.get(brand, 0)
        price_buckets[item_id] = _price_to_bucket(price)
        title_rows.append({
            "item_id": item_id,
            "parent_asin": id_to_asin[item_id],
            "title": title,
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
        num_price_buckets=np.int32(NUM_PRICE_BUCKETS),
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


def load_item_metadata(data_dir: str | Path) -> dict[str, np.ndarray | int]:
    """Load ``item_metadata.npz`` written by :func:`write_item_metadata`."""
    path = Path(data_dir) / "item_metadata.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"item_metadata.npz not found in {data_dir}. "
            "Set dataset.meta_url in config and re-run preprocess."
        )
    data = np.load(path)
    out = {
        "category_ids": data["category_ids"],
        "brand_ids": data["brand_ids"],
        "price_buckets": data["price_buckets"],
        "num_categories": int(data["num_categories"]),
        "num_brands": int(data["num_brands"]),
        "num_price_buckets": int(data["num_price_buckets"]),
    }
    if "latitudes" in data and "longitudes" in data:
        out["latitudes"] = data["latitudes"]
        out["longitudes"] = data["longitudes"]
    if "geo_neighbors" in data:
        out["geo_neighbors"] = data["geo_neighbors"]
    if "multi_category_ids" in data:
        out["multi_category_ids"] = data["multi_category_ids"]
    if "avg_ratings" in data:
        out["avg_ratings"] = data["avg_ratings"]
    if "num_reviews" in data:
        out["num_reviews"] = data["num_reviews"]
    return out


def write_title_embeddings(
    output_dir: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 256,
    encode_fn=None,
) -> dict[str, int]:
    """Encode item titles from ``item_titles.parquet`` into ``item_title_embs.npy``.

    Saves a ``(vocab_size + 1, emb_dim)`` ``float16`` array aligned to item IDs
    (row 0 and items without titles are zero vectors).

    Args:
        output_dir: Directory containing ``item_titles.parquet`` and ``vocab_size.txt``.
        model_name: HuggingFace / sentence-transformers model name.
        batch_size: Encoding batch size.
        encode_fn: Optional ``(list[str]) -> np.ndarray`` override (for unit tests).

    Returns:
        Summary dict with ``encoded``, ``vocab_size``, ``emb_dim``.
    """
    out = Path(output_dir)
    vocab_size = int((out / "vocab_size.txt").read_text().strip())
    titles_path = out / "item_titles.parquet"
    if not titles_path.exists():
        raise FileNotFoundError(
            f"item_titles.parquet not found in {output_dir}. Run write_item_metadata first."
        )

    tdf = pd.read_parquet(titles_path)
    tdf = tdf[tdf["title"].astype(str).str.strip() != ""]
    item_ids = tdf["item_id"].astype(int).tolist()
    texts = tdf["title"].astype(str).tolist()

    if encode_fn is None:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(model_name)
        emb_dim = int(st_model.get_sentence_embedding_dimension() or 384)
        table = np.zeros((vocab_size + 1, emb_dim), dtype=np.float16)
        chunk_size = 100_000
        for start in range(0, len(texts), chunk_size):
            chunk_texts = texts[start : start + chunk_size]
            chunk_ids = item_ids[start : start + chunk_size]
            vecs = st_model.encode(
                chunk_texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            for idx, item_id in enumerate(chunk_ids):
                if 0 < item_id <= vocab_size:
                    table[item_id] = vecs[idx].astype(np.float16)
    else:
        vecs = np.asarray(encode_fn(texts), dtype=np.float32)
        emb_dim = int(vecs.shape[1]) if len(vecs) > 0 else 384
        table = np.zeros((vocab_size + 1, emb_dim), dtype=np.float16)
        for idx, item_id in enumerate(item_ids):
            if 0 < item_id <= vocab_size:
                table[item_id] = vecs[idx].astype(np.float16)

    np.save(out / "item_title_embs.npy", table)
    return {"encoded": len(item_ids), "vocab_size": vocab_size, "emb_dim": emb_dim}


def load_title_embeddings(data_dir: str | Path, as_float16: bool = False) -> np.ndarray:
    """Load ``item_title_embs.npy`` as ``(vocab_size + 1, emb_dim)``."""
    path = Path(data_dir) / "item_title_embs.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"item_title_embs.npy not found in {data_dir}. "
            "Set model.use_title_embeddings: true and re-run preprocess."
        )
    arr = np.load(path)
    return arr.astype(np.float16) if as_float16 else arr.astype(np.float32)
