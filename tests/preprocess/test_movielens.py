"""Fast unit tests for MovieLens-1M and MovieLens-20M preprocessing."""
from pathlib import Path

import pandas as pd

from hstu_rec.dataset import load_config
from hstu_rec.preprocess.metadata import load_item_metadata
from hstu_rec.preprocess.movielens import (
    _extract_decade_bucket,
    load_movielens_reviews,
    write_movielens_metadata,
)


def test_extract_decade_bucket():
    assert _extract_decade_bucket("Toy Story (1995)") == 10
    assert _extract_decade_bucket("The Matrix (1999)") == 10
    assert _extract_decade_bucket("No Year Here") == 0


def test_load_movielens_1m_and_metadata(tmp_path):
    extract_dir = tmp_path / "ml-1m"
    extract_dir.mkdir()

    # 5 users × 5 movies = 25 rows + 1 sparse user
    lines = []
    for u in range(1, 6):
        for m in range(1, 6):
            lines.append(f"{u}::{m}::{(m % 5) + 1}::{1000 + m}")
    lines.append("99::1::5::2000")  # sparse user
    (extract_dir / "ratings.dat").write_text("\n".join(lines) + "\n")

    movies = [
        "1::Toy Story (1995)::Animation|Children's|Comedy",
        "2::Jumanji (1995)::Adventure|Children's|Fantasy",
        "3::Grumpier Old Men (1995)::Comedy|Romance",
        "4::Waiting to Exhale (1995)::Comedy|Drama",
        "5::Father of the Bride Part II (1995)::Comedy",
    ]
    (extract_dir / "movies.dat").write_text("\n".join(movies) + "\n", encoding="latin-1")

    df = load_movielens_reviews(extract_dir, fmt="movielens_1m", min_interactions=5)
    assert list(df.columns) == ["user_id", "parent_asin", "timestamp", "rating"]
    assert "99" not in df["user_id"].values
    assert len(df) == 25

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    pd.DataFrame({"parent_asin": ["1", "2", "3", "4", "5"], "item_id": [1, 2, 3, 4, 5]}).to_parquet(
        out_dir / "item_map.parquet", index=False
    )
    (out_dir / "vocab_size.txt").write_text("5")

    stats = write_movielens_metadata(extract_dir, fmt="movielens_1m", output_dir=out_dir)
    assert stats["matched"] == 5
    meta = load_item_metadata(out_dir)
    assert meta["category_ids"].shape == (6,)
    assert meta["price_buckets"][1] == 10  # 1990s decade
    titles = pd.read_parquet(out_dir / "item_titles.parquet")
    assert any("Toy Story (1995)" in t and "Animation" in t for t in titles["title"])


def test_load_movielens_20m_csv(tmp_path):
    extract_dir = tmp_path / "ml-20m"
    extract_dir.mkdir()

    rows = ["userId,movieId,rating,timestamp"]
    for u in range(1, 6):
        for m in range(1, 6):
            rows.append(f"{u},{m},4.5,{2000 + m}")
    (extract_dir / "ratings.csv").write_text("\n".join(rows) + "\n")

    df = load_movielens_reviews(extract_dir, fmt="movielens_20m", min_interactions=5)
    assert len(df) == 25
    assert set(df["rating"].unique()) == {4}  # round(4.5) -> 4


def test_movielens_yaml_configs_load():
    root = Path(__file__).parent.parent.parent / "configs"
    ml1m = load_config(root / "ml_1m.yaml")
    ml20m = load_config(root / "ml_20m.yaml")
    assert ml1m.dataset.format == "movielens_1m"
    assert ml1m.model.max_sequence_length == 200
    assert ml20m.dataset.format == "movielens_20m"
    assert ml20m.model.model_dim == 128
