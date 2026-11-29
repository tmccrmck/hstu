"""Fast tests for item metadata preprocessing (no TF/JAX required)."""
import json
import numpy as np
import pandas as pd
import pytest

from hstu_rec.preprocess.metadata import (
    NUM_PRICE_BUCKETS,
    _parse_price,
    _price_to_bucket,
    load_item_metadata,
    load_title_embeddings,
    write_item_metadata,
    write_title_embeddings,
)


def test_parse_price_handles_formats():
    assert _parse_price(29.99) == pytest.approx(29.99)
    assert _parse_price("$1,299.50") == pytest.approx(1299.50)
    assert _parse_price("None") is None
    assert _parse_price(None) is None
    assert _parse_price(-5.0) is None
    assert _parse_price("N/A") is None


def test_price_to_bucket_range():
    assert _price_to_bucket(None) == 0
    assert _price_to_bucket(0.0) == 0
    b_low = _price_to_bucket(5.0)
    b_high = _price_to_bucket(500.0)
    assert 1 <= b_low < b_high < NUM_PRICE_BUCKETS
    assert _price_to_bucket(1_000_000.0) == NUM_PRICE_BUCKETS - 1


def test_write_and_load_item_metadata(tmp_path):
    # Create item_map.parquet + vocab_size.txt for 3 items
    pd.DataFrame({
        "parent_asin": ["A1", "A2", "A3"],
        "item_id": [1, 2, 3],
    }).to_parquet(tmp_path / "item_map.parquet", index=False)
    (tmp_path / "vocab_size.txt").write_text("3")

    meta_rows = [
        {"parent_asin": "A1", "main_category": "Video Games", "store": "Nintendo", "price": 59.99, "title": "Zelda"},
        {"parent_asin": "A2", "main_category": "Video Games", "store": "Sony", "price": "$19.99", "title": "God of War"},
        # A3 intentionally missing from metadata → should default to 0s
        {"parent_asin": "UNRELATED", "main_category": "Books", "store": "Other", "price": 10.0, "title": "Ignore Me"},
    ]
    meta_path = tmp_path / "meta.jsonl"
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n")

    stats = write_item_metadata(meta_path, tmp_path)
    assert stats["matched"] == 2
    assert stats["vocab_size"] == 3
    assert stats["num_categories"] == 2  # 0 + "Video Games"
    assert stats["num_brands"] == 3      # 0 + Nintendo + Sony

    loaded = load_item_metadata(tmp_path)
    assert loaded["category_ids"].shape == (4,)
    assert loaded["category_ids"][0] == 0   # padding
    assert loaded["category_ids"][1] == loaded["category_ids"][2] > 0
    assert loaded["category_ids"][3] == 0   # missing item
    assert loaded["brand_ids"][1] != loaded["brand_ids"][2]
    assert loaded["price_buckets"][1] > loaded["price_buckets"][2] > 0
    assert loaded["price_buckets"][3] == 0

    titles_df = pd.read_parquet(tmp_path / "item_titles.parquet")
    assert set(titles_df["parent_asin"]) == {"A1", "A2"}
    assert set(titles_df["title"]) == {"Zelda", "God of War"}

    # Test title embedding writer + loader with a deterministic mock encoder
    def _mock_encode(texts):
        return np.ones((len(texts), 8), dtype=np.float32) * np.arange(1, len(texts) + 1)[:, None]

    tstats = write_title_embeddings(tmp_path, encode_fn=_mock_encode)
    assert tstats == {"encoded": 2, "vocab_size": 3, "emb_dim": 8}
    embs = load_title_embeddings(tmp_path)
    assert embs.shape == (4, 8)
    assert embs.dtype == np.float32
    np.testing.assert_allclose(embs[0], 0.0)  # padding
    np.testing.assert_allclose(embs[3], 0.0)  # missing item
    assert float(np.linalg.norm(embs[1])) > 0.0
    assert float(np.linalg.norm(embs[2])) > 0.0
