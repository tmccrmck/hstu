"""Inference CLI for next-item recommendation from a trained HSTU checkpoint.

Usage::

    uv run recommend \\
        --config configs/video_games.yaml \\
        --data   data/video_games \\
        --model  runs/video_games/model.weights.h5 \\
        --items  B001234567,B007654321 \\
        --top-k  10
"""
from __future__ import annotations

import argparse
from pathlib import Path


def recommend_ids(
    model,
    history_ids: list[int],
    max_sequence_length: int,
    top_k: int = 10,
    timestamps: list[int] | None = None,
    use_timestamps: bool = False,
    ratings: list[int] | None = None,
    use_ratings: bool = False,
    exclude_seen: bool = True,
) -> list[tuple[int, float]]:
    """Return top-K ``(item_id, score)`` recommendations for a single user history."""
    import numpy as np
    from hstu_rec.preprocess.tfrecords import _pad_left

    padded_ids = np.array([_pad_left(history_ids, max_sequence_length)], dtype=np.int32)
    inputs: dict[str, np.ndarray] = {"input_ids": padded_ids}
    if use_timestamps:
        ts = timestamps if timestamps is not None else list(range(1, len(history_ids) + 1))
        inputs["timestamps"] = np.array([_pad_left(ts, max_sequence_length)], dtype=np.int32)
    if use_ratings:
        rat = ratings if ratings is not None else [5] * len(history_ids)
        inputs["ratings"] = np.array([_pad_left(rat, max_sequence_length)], dtype=np.int32)

    logits = np.asarray(model(inputs, training=False))[0].copy()  # (vocab_size+1,)
    logits[0] = -1e9  # never recommend padding
    if exclude_seen:
        for seen_id in history_ids:
            if 0 < seen_id < len(logits):
                logits[seen_id] = -1e9

    k = min(top_k, len(logits) - 1)
    top_idx = np.argpartition(-logits, k)[:k]
    top_idx = top_idx[np.argsort(-logits[top_idx])]
    return [(int(idx), float(logits[idx])) for idx in top_idx]


def main(
    config_path: str | None = None,
    data_dir: str | None = None,
    model_path: str | None = None,
    items: str | None = None,
    top_k: int = 10,
) -> None:
    if any(a is None for a in (config_path, data_dir, model_path, items)):
        parser = argparse.ArgumentParser(description="Recommend next items with HSTU")
        parser.add_argument("--config", required=True, help="Path to YAML config")
        parser.add_argument("--data", required=True, help="Preprocessed data directory")
        parser.add_argument("--model", required=True, help="Path to saved .weights.h5")
        parser.add_argument(
            "--items", required=True, help="Comma-separated parent_asin history (oldest→newest)"
        )
        parser.add_argument("--top-k", type=int, default=10, help="Number of items to return")
        args = parser.parse_args()
        config_path = args.config
        data_dir = args.data
        model_path = args.model
        items = args.items
        top_k = args.top_k

    import keras
    import numpy as np
    import pandas as pd
    from hstu_rec.dataset import load_config
    from hstu_rec.train import build_model

    config = load_config(config_path)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
    data = Path(data_dir)
    vocab_size = int((data / "vocab_size.txt").read_text().strip())

    item_df = pd.read_parquet(data / "item_map.parquet")
    asin_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    id_to_asin = dict(zip(item_df["item_id"], item_df["parent_asin"]))

    titles: dict[int, str] = {}
    titles_path = data / "item_titles.parquet"
    if titles_path.exists():
        tdf = pd.read_parquet(titles_path)
        titles = dict(zip(tdf["item_id"], tdf["title"]))

    raw_asins = [a.strip() for a in items.split(",") if a.strip()]
    history_ids = [int(asin_to_id[a]) for a in raw_asins if a in asin_to_id]
    if not history_ids:
        raise ValueError(f"None of the provided ASINs were found in {data / 'item_map.parquet'}")

    item_metadata = None
    if config.model.use_item_metadata:
        from hstu_rec.preprocess.metadata import load_item_metadata
        item_metadata = load_item_metadata(data_dir)

    title_embeddings = None
    if config.model.use_title_embeddings:
        from hstu_rec.preprocess.metadata import load_title_embeddings
        title_embeddings = load_title_embeddings(data_dir, as_float16=True)

    sid_arr = None
    if config.model.use_semantic_ids or config.model.history_profile == "sid":
        from hstu_rec.preprocess.semantic_ids import load_or_build_semantic_ids, load_semantic_ids
        sid_arr = load_semantic_ids(Path(model_path).parent, vocab_size=vocab_size)
        if sid_arr is None:
            sid_arr = load_or_build_semantic_ids(
                data_dir=data_dir,
                item_metadata=item_metadata,
                title_embeddings=title_embeddings,
                num_levels=config.model.semantic_id_levels,
                codebook_size=config.model.semantic_id_codebook_size,
                vocab_size=vocab_size,
            )

    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=0.0,
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
        use_timestamps=config.model.use_timestamps,
        item_metadata=item_metadata,
        use_ratings=config.model.use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=config.model.use_spatial_bias,
        use_periodic_time=config.model.use_periodic_time,
        use_candidate_distance_bias=config.model.use_candidate_distance_bias,
        semantic_ids=sid_arr if config.model.use_semantic_ids else None,
        semantic_codebook_size=config.model.semantic_id_codebook_size,
        semantic_id_aux_weight=config.model.semantic_id_aux_weight,
        use_gated_fusion=config.model.use_gated_fusion,
        history_profile=config.model.history_profile,
        profile_semantic_ids=sid_arr if config.model.history_profile == "sid" else None,
    )

    dummy = {"input_ids": np.zeros((1, config.model.max_sequence_length), dtype=np.int32)}
    if config.model.use_timestamps or config.model.use_periodic_time:
        dummy["timestamps"] = np.zeros((1, config.model.max_sequence_length), dtype=np.int32)
    if config.model.use_ratings:
        dummy["ratings"] = np.zeros((1, config.model.max_sequence_length), dtype=np.int32)
    if config.model.history_profile not in (None, "none"):
        dummy["old_ids"] = np.zeros((1, max(1, config.dataset.history_profile_len)), dtype=np.int32)
    model(dummy, training=True)
    model.load_weights(model_path)

    recs = recommend_ids(
        model,
        history_ids=history_ids,
        max_sequence_length=config.model.max_sequence_length,
        top_k=top_k,
        use_timestamps=config.model.use_timestamps or config.model.use_periodic_time,
        use_ratings=config.model.use_ratings,
    )

    print(f"Top-{len(recs)} recommendations for {len(history_ids)} history item(s):")
    for rank, (item_id, score) in enumerate(recs, start=1):
        asin = id_to_asin.get(item_id, str(item_id))
        title = titles.get(item_id, "")
        suffix = f"  {title}" if title else ""
        print(f"  {rank:2d}. {asin}  (score={score:6.2f}){suffix}")
