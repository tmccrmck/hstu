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


def _default_timestamps(n: int, end_ts: int) -> list[int]:
    """Fallback history timestamps when none are supplied: one visit per day ending at ``end_ts``."""
    return [int(end_ts - (n - i) * 86_400) for i in range(n)]


def build_inputs(
    history_ids: list[int],
    max_sequence_length: int,
    timestamps: list[int] | None = None,
    use_timestamps: bool = False,
    ratings: list[int] | None = None,
    use_ratings: bool = False,
    target_timestamp: int | None = None,
    use_target_time: bool = False,
    history_profile_len: int = 0,
) -> dict:
    """Build a single-user model input dict matching the eval TFRecord layout.

    Mirrors ``write_tfrecords_from_arrays``: the most recent ``max_sequence_length`` visits go in
    ``input_ids`` and up to ``history_profile_len`` earlier visits go in ``old_ids``. Missing
    ratings default to the neutral value 0 (padding/unknown) rather than a fake 5 stars.
    """
    import time

    import numpy as np
    from hstu_rec.preprocess.tfrecords import _pad_left

    n = len(history_ids)
    if timestamps is not None and len(timestamps) != n:
        raise ValueError(f"timestamps has {len(timestamps)} entries but history has {n}")
    if ratings is not None and len(ratings) != n:
        raise ValueError(f"ratings has {len(ratings)} entries but history has {n}")

    now = int(time.time())
    tgt_ts = int(target_timestamp) if target_timestamp is not None else now
    if timestamps is None and (use_timestamps or use_target_time):
        timestamps = _default_timestamps(n, tgt_ts)

    split = max(0, n - max_sequence_length)
    window_ids = history_ids[split:]
    inputs: dict[str, np.ndarray] = {
        "input_ids": np.array([_pad_left(window_ids, max_sequence_length)], dtype=np.int32)
    }
    if use_timestamps or use_target_time:
        inputs["timestamps"] = np.array(
            [_pad_left(list(timestamps[split:]), max_sequence_length)], dtype=np.int32
        )
    if use_ratings:
        rat = list(ratings[split:]) if ratings is not None else [0] * len(window_ids)
        inputs["ratings"] = np.array([_pad_left(rat, max_sequence_length)], dtype=np.int32)
    if use_target_time:
        inputs["target_timestamps"] = np.array([tgt_ts], dtype=np.int32)
    if history_profile_len > 0:
        inputs["old_ids"] = np.array(
            [_pad_left(history_ids[:split], history_profile_len)], dtype=np.int32
        )
    return inputs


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
    target_timestamp: int | None = None,
    use_target_time: bool = False,
    history_profile_len: int = 0,
    reranker=None,
    reranker_k: int = 256,
) -> list[tuple[int, float]]:
    """Return top-K ``(item_id, score)`` recommendations for a single user history.

    When ``reranker`` (an :class:`HSTUStage2Reranker`) is provided, Stage-1 retrieves
    the top-``reranker_k`` candidates + decomposed scores and ``reranker`` produces the
    final ranking.
    """
    import numpy as np

    inputs = build_inputs(
        history_ids,
        max_sequence_length,
        timestamps=timestamps,
        use_timestamps=use_timestamps or (reranker is not None),
        ratings=ratings,
        use_ratings=use_ratings or (reranker is not None),
        target_timestamp=target_timestamp,
        use_target_time=use_target_time or (reranker is not None),
        history_profile_len=history_profile_len,
    )
    if reranker is not None:
        from hstu_rec.evaluate import _precompute_norm_table_chunked
        from hstu_rec.reranker.mine import retrieve_top_k_with_scores

        norm_table = _precompute_norm_table_chunked(model)
        cand_ids, s1_scores = retrieve_top_k_with_scores(
            model, inputs, norm_table, k=reranker_k, exclude_seen=exclude_seen
        )
        rr_inputs = {**inputs, "cand_ids": cand_ids, "stage1_scores": s1_scores}
        rr_logits = np.asarray(reranker(rr_inputs, training=False))[0]
        cand_np = np.asarray(cand_ids, dtype=np.int32)[0]
        k = min(top_k, len(cand_np))
        order = np.argsort(-rr_logits)[:k]
        return [(int(cand_np[i]), float(rr_logits[i])) for i in order if cand_np[i] > 0]
    if (
        getattr(model, "_vocab_size", 0) > 500_000
        and hasattr(model, "score_with_table")
    ):
        from hstu_rec.evaluate import _precompute_norm_table_chunked

        norm_table = _precompute_norm_table_chunked(model)
        logits = np.asarray(model.score_with_table(inputs, norm_table))[0].copy()
    else:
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
    timestamps: str | None = None,
    ratings: str | None = None,
    target_time: int | None = None,
    reranker_dir: str | None = None,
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
        parser.add_argument(
            "--timestamps", default=None,
            help="Comma-separated Unix seconds per history item (default: one per day ending now)",
        )
        parser.add_argument(
            "--ratings", default=None, help="Comma-separated 1-5 ratings per history item (default: unknown)"
        )
        parser.add_argument(
            "--target-time", type=int, default=None,
            help="Unix seconds of the query/visit time for target-time models (default: now)",
        )
        parser.add_argument(
            "--reranker-dir", default=None,
            help="Optional Stage-2 reranker directory (reranker.weights.h5 + reranker_config.json)",
        )
        args = parser.parse_args()
        config_path = args.config
        data_dir = args.data
        model_path = args.model
        items = args.items
        top_k = args.top_k
        timestamps = args.timestamps
        ratings = args.ratings
        target_time = args.target_time
        reranker_dir = args.reranker_dir

    import keras
    import pandas as pd
    from hstu_rec.dataset import load_config
    from hstu_rec.model import build_model_from_config

    config = load_config(config_path)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
    data = Path(data_dir)

    item_df = pd.read_parquet(data / "item_map.parquet")
    asin_to_id = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    id_to_asin = dict(zip(item_df["item_id"], item_df["parent_asin"]))

    titles: dict[int, str] = {}
    titles_path = data / "item_titles.parquet"
    if titles_path.exists():
        tdf = pd.read_parquet(titles_path)
        titles = dict(zip(tdf["item_id"], tdf["title"]))

    raw_asins = [a.strip() for a in items.split(",") if a.strip()]
    ts_list = [int(t) for t in timestamps.split(",")] if timestamps else None
    rat_list = [int(r) for r in ratings.split(",")] if ratings else None
    for name, lst in (("timestamps", ts_list), ("ratings", rat_list)):
        if lst is not None and len(lst) != len(raw_asins):
            raise ValueError(f"--{name} has {len(lst)} entries but --items has {len(raw_asins)}")
    keep = [i for i, a in enumerate(raw_asins) if a in asin_to_id]
    history_ids = [int(asin_to_id[raw_asins[i]]) for i in keep]
    if ts_list is not None:
        ts_list = [ts_list[i] for i in keep]
    if rat_list is not None:
        rat_list = [rat_list[i] for i in keep]
    if not history_ids:
        raise ValueError(f"None of the provided ASINs were found in {data / 'item_map.parquet'}")

    model = build_model_from_config(config, data_dir, for_eval=True, weights_path=model_path)

    reranker = None
    reranker_k = 256
    if reranker_dir is not None:
        import json
        from hstu_rec.evaluate import _precompute_norm_table_chunked
        from hstu_rec.reranker.train import build_reranker_from_stage1_config

        rr_p = Path(reranker_dir)
        rr_cfg = json.loads((rr_p / "reranker_config.json").read_text())
        reranker_k = int(rr_cfg["k_candidates"])
        norm_table = _precompute_norm_table_chunked(model)
        reranker = build_reranker_from_stage1_config(
            config,
            data_dir,
            rr_p,
            stage1_norm_table=norm_table,
            model_dim=rr_cfg["model_dim"],
            num_heads=rr_cfg["num_heads"],
            num_cross_layers=rr_cfg["num_cross_layers"],
            num_listwise_layers=rr_cfg["num_listwise_layers"],
            use_cross_attn=rr_cfg["use_cross_attn"],
            use_listwise_attn=rr_cfg["use_listwise_attn"],
            weights_path=rr_p / "reranker.weights.h5",
            k_candidates=reranker_k,
        )

    profile_len = config.dataset.history_profile_len if config.model.history_profile != "none" else 0
    recs = recommend_ids(
        model,
        history_ids=history_ids,
        max_sequence_length=config.model.max_sequence_length,
        top_k=top_k,
        timestamps=ts_list,
        use_timestamps=config.model.use_timestamps or config.model.use_periodic_time,
        ratings=rat_list,
        use_ratings=config.model.use_ratings,
        target_timestamp=target_time,
        use_target_time=config.model.use_target_time,
        history_profile_len=max(1, profile_len) if config.model.history_profile != "none" else 0,
        reranker=reranker,
        reranker_k=reranker_k,
    )

    print(f"Top-{len(recs)} recommendations for {len(history_ids)} history item(s):")
    for rank, (item_id, score) in enumerate(recs, start=1):
        asin = id_to_asin.get(item_id, str(item_id))
        title = titles.get(item_id, "")
        suffix = f"  {title}" if title else ""
        print(f"  {rank:2d}. {asin}  (score={score:6.2f}){suffix}")
