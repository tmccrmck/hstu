from __future__ import annotations

import argparse
from pathlib import Path


def evaluate(model, test_ds, steps: int | None = None) -> dict[str, float]:
    """Compute HR@10 and NDCG@10 over an entire test dataset (or ``steps`` batches).

    Uses ``model.evaluate()`` so the forward pass and metric updates are
    JIT-compiled on the JAX backend instead of running eager per-batch.
    """
    import keras

    use_cache = (
        hasattr(model, "cache_eval_table")
        and keras.distribution.distribution() is None
        and getattr(model, "_vocab_size_with_pad", 0) <= 500_000
    )
    if use_cache:
        model.cache_eval_table()
    try:
        metrics = model.evaluate(test_ds, steps=steps, return_dict=True, verbose=0)
    finally:
        if use_cache and hasattr(model, "clear_eval_table"):
            model.clear_eval_table()
    n_users = int(round(float(model._hr_metric._count)))

    return {
        "hr@10": float(metrics["hr_at_10"]),
        "ndcg@10": float(metrics["ndcg_at_10"]),
        "n_users": n_users,
    }


def main(
    config_path: str | None = None,
    data_dir: str | None = None,
    model_path: str | None = None,
    max_eval_users: int | None = None,
) -> None:
    """CLI entry point for evaluation.

    Rebuilds the model architecture from config, loads saved weights, then
    runs HR@10 and NDCG@10 over the full test split (or ``max_eval_users``).

    Usage::

        uv run evaluate \\
            --config configs/gmaps_ny.yaml \\
            --data   data/gmaps_ny \\
            --model  runs/gmaps_ny/model.weights.h5
    """
    if any(a is None for a in (config_path, data_dir, model_path)):
        parser = argparse.ArgumentParser(description="Evaluate HSTU recommender")
        parser.add_argument("--config", required=True, help="Path to YAML config")
        parser.add_argument("--data",   required=True, help="Directory with TFRecords")
        parser.add_argument("--model",  required=True, help="Path to saved .weights.h5 file")
        parser.add_argument("--max-eval-users", type=int, default=None, help="Optional cap on test users evaluated")
        args = parser.parse_args()
        config_path = args.config
        data_dir    = args.data
        model_path  = args.model
        max_eval_users = args.max_eval_users

    import keras
    import numpy as np
    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.train import build_model, setup_distribution

    config = load_config(config_path)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
    num_devices = setup_distribution(config)

    vocab_size_path = Path(data_dir) / "vocab_size.txt"
    if not vocab_size_path.exists():
        raise FileNotFoundError(
            f"vocab_size.txt not found in {data_dir}. Run preprocess first."
        )
    vocab_size = int(vocab_size_path.read_text().strip())

    item_metadata = None
    if config.model.use_item_metadata:
        from hstu_rec.preprocess.metadata import load_item_metadata
        item_metadata = load_item_metadata(data_dir)

    title_embeddings = None
    if config.model.use_title_embeddings:
        from hstu_rec.preprocess.metadata import load_title_embeddings
        title_embeddings = load_title_embeddings(data_dir, as_float16=True)

    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=0.0,  # no dropout at eval time
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
        use_timestamps=config.model.use_timestamps,
        item_metadata=item_metadata,
        use_ratings=config.model.use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=config.model.use_spatial_bias,
        use_periodic_time=config.model.use_periodic_time,
        use_candidate_distance_bias=config.model.use_candidate_distance_bias,
    )

    # Build weights by running a single dummy forward pass, then load checkpoint.
    dummy_bs = num_devices
    dummy = {"input_ids": np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)}
    if config.model.use_timestamps or config.model.use_periodic_time:
        dummy["timestamps"] = np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)
    if config.model.use_ratings:
        dummy["ratings"] = np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)
    model(dummy, training=False)
    model.load_weights(model_path)

    test_factory = make_data_factory(config, data_dir, "test")
    if num_devices > 1:
        test_factory.drop_remainder = True
    steps = (
        max(1, max_eval_users // test_factory.batch_size)
        if max_eval_users is not None
        else None
    )
    test_ds = test_factory.make()
    results = evaluate(model, test_ds, steps=steps)

    print(f"Test users evaluated : {results['n_users']}")
    print(f"HR@10                : {results['hr@10']:.4f}")
    print(f"NDCG@10              : {results['ndcg@10']:.4f}")
