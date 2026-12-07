from __future__ import annotations

import argparse
from pathlib import Path


def _precompute_norm_table_chunked(model, chunk_size: int = 262_144):
    """Build L2-normalized full item table once in compute_dtype (fp16/bf16/fp32) using chunks."""
    import jax.numpy as jnp
    import keras

    if hasattr(model, "ensure_built"):
        model.ensure_built()
    emb = model.embedding_table.value
    n = int(emb.shape[0])
    policy_dtype = keras.mixed_precision.global_policy().compute_dtype
    out_dtype = (
        jnp.bfloat16
        if policy_dtype == "bfloat16"
        else (jnp.float16 if policy_dtype == "float16" else jnp.float32)
    )
    chunks = []
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        part = jnp.asarray(emb[s:e], dtype=jnp.float32)
        if model.meta_encoder is not None:
            part = jnp.asarray(model.meta_encoder.fused_chunk(s, e, part), dtype=jnp.float32)
        norm = jnp.sqrt(jnp.sum(part * part, axis=-1, keepdims=True) + 1e-6)
        chunks.append((part / norm).astype(out_dtype))
    table = jnp.concatenate(chunks, axis=0)
    dist = keras.distribution.distribution()
    if isinstance(dist, keras.distribution.ModelParallel) and dist.device_mesh is not None:
        mesh = dist.device_mesh
        if table.shape[-1] % mesh.shape[0] == 0:
            layout = keras.distribution.TensorLayout(axes=(None, mesh.axis_names[0]), device_mesh=mesh)
            table = keras.distribution.distribute_tensor(table, layout)
    elif dist is not None and getattr(dist, "device_mesh", None) is not None:
        layout = keras.distribution.TensorLayout(axes=(None, None), device_mesh=dist.device_mesh)
        table = keras.distribution.distribute_tensor(table, layout)
    return table


def _evaluate_with_precomputed_table(
    model, test_ds, steps: int | None = None, k: int = 10, chunk_size: int = 262_144,
    item_buckets=None,
) -> dict:
    """Fast JAX eval (single-device, DataParallel, and ModelParallel) with 0 GB MLIR capture.

    Builds the normalized item table once (sharded under ModelParallel), then scores
    batches with a jitted top-k step. Reports per-slice metrics by user history length
    and, when ``item_buckets`` is given, by target-POI popularity (head / torso / tail).
    """
    import jax
    import jax.numpy as jnp
    import keras
    import numpy as np
    from hstu_rec.slices import (
        POPULARITY_NAMES,
        SliceAccumulator,
        length_bucket_names,
        length_buckets,
    )

    norm_table = _precompute_norm_table_chunked(model, chunk_size=chunk_size)
    discounts = 1.0 / jnp.log2(jnp.arange(2, k + 2, dtype=jnp.float32))
    all_vars = list(model.trainable_variables) + list(model.non_trainable_variables)
    var_values = [v.value for v in all_vars]
    dist = keras.distribution.distribution()

    def _shard_batch_arr(arr):
        if dist is None:
            return arr
        return keras.distribution.distribute_tensor(arr, dist.get_data_layout(arr.shape))

    @jax.jit
    def eval_step(inputs, targets, table, v_vals):
        with keras.StatelessScope(state_mapping=list(zip(all_vars, v_vals))):
            logits = model.score_with_table(inputs, table)
        _, top_idx = jax.lax.top_k(logits, k)
        hits = (top_idx == targets[:, None]).astype(jnp.float32)
        return jnp.max(hits, axis=-1), jnp.sum(hits * discounts[None, :], axis=-1)

    buckets_np = np.asarray(item_buckets, dtype=np.int32) if item_buckets is not None else None
    max_len = getattr(model, "_max_sequence_length", None)
    len_names = length_bucket_names(max_len=max_len)
    acc = SliceAccumulator()
    total_hr = 0.0
    total_ndcg = 0.0
    total_users = 0
    for step_idx, batch in enumerate(test_ds):
        if steps is not None and step_idx >= steps:
            break
        if len(batch) == 3:
            batch_x, batch_y, batch_w = batch
            w_mask = np.asarray(batch_w, dtype=np.float32) > 0.0
        else:
            batch_x, batch_y = batch
            w_mask = None
        x_np = {key: np.asarray(val) for key, val in batch_x.items()}
        y_np = np.asarray(batch_y, dtype=np.int32)
        x_dev = {key: _shard_batch_arr(val) for key, val in x_np.items()}
        y_dev = _shard_batch_arr(y_np)
        hits_d, gains_d = eval_step(x_dev, y_dev, norm_table, var_values)
        hits = np.asarray(hits_d, dtype=np.float64)
        gains = np.asarray(gains_d, dtype=np.float64)
        if w_mask is not None:
            hits = hits[w_mask]
            gains = gains[w_mask]
            input_ids_real = x_np["input_ids"][w_mask]
            y_real = y_np[w_mask]
        else:
            input_ids_real = x_np["input_ids"]
            y_real = y_np
        total_hr += float(hits.sum())
        total_ndcg += float(gains.sum())
        total_users += int(y_real.shape[0])

        lb = length_buckets(np.count_nonzero(input_ids_real, axis=1))
        for b_idx, b_name in len_names.items():
            acc.add(b_name, hits, gains, lb == b_idx)
        if buckets_np is not None:
            pb = buckets_np[y_real]
            for b_idx, b_name in POPULARITY_NAMES.items():
                acc.add(f"item {b_name}", hits, gains, pb == b_idx)

    denom = max(total_users, 1)
    return {
        "hr@10": total_hr / denom,
        "ndcg@10": total_ndcg / denom,
        "n_users": total_users,
        "slices": acc.results(),
    }


def _pad_dataset_to_batch_size(ds, batch_size: int):
    """Pad any trailing partial batch to ``batch_size`` with ``sample_weight=0.0``."""
    import tensorflow as tf

    def _pad_batch(x, y):
        b = tf.shape(y)[0]
        pad = batch_size - b
        w = tf.concat(
            [tf.ones([b], dtype=tf.float32), tf.zeros([pad], dtype=tf.float32)], axis=0
        )
        x_pad = {
            k: tf.pad(v, [[0, pad]] + [[0, 0]] * (len(v.shape) - 1))
            for k, v in x.items()
        }
        y_pad = tf.pad(y, [[0, pad]])
        return x_pad, y_pad, w

    return ds.map(_pad_batch, num_parallel_calls=tf.data.AUTOTUNE)


def evaluate(model, test_ds, steps: int | None = None, item_buckets=None) -> dict:
    """Compute HR@10 and NDCG@10 over an entire test dataset (or ``steps`` batches).

    On a single JAX device, uses the precomputed-table path, which also reports
    per-slice metrics (history length, and target popularity when ``item_buckets`` is
    given). Under a multi-device distribution, falls back to sharded ``model.evaluate()``
    (overall metrics only).
    """
    import keras

    if hasattr(model, "ensure_built"):
        model.ensure_built()

    vocab_size = getattr(model, "_vocab_size_with_pad", 0)
    dist = keras.distribution.distribution()
    if keras.backend.backend() == "jax":
        return _evaluate_with_precomputed_table(
            model, test_ds, steps=steps, item_buckets=item_buckets
        )

    # Cache normalized table in compute_dtype for <=500k vocabs (including DataParallel)
    use_cache = (
        hasattr(model, "cache_eval_table")
        and vocab_size <= 500_000
        and not isinstance(dist, keras.distribution.ModelParallel)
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
    # Only shard across devices when the catalogue needs it (ModelParallel). Otherwise evaluate
    # on one device: exact (no padding), and reports per-slice metrics.
    num_devices = setup_distribution(config) if config.training.shard_embeddings else 1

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
        semantic_ids=sid_arr if config.model.use_semantic_ids else None,
        semantic_codebook_size=config.model.semantic_id_codebook_size,
        semantic_id_aux_weight=config.model.semantic_id_aux_weight,
        use_gated_fusion=config.model.use_gated_fusion,
        history_profile=config.model.history_profile,
        profile_semantic_ids=sid_arr if config.model.history_profile == "sid" else None,
    )

    # Build weights in O(B*L) without materializing the full vocab table, then load checkpoint.
    dummy_bs = num_devices
    dummy = {"input_ids": np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)}
    if config.model.use_timestamps or config.model.use_periodic_time:
        dummy["timestamps"] = np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)
    if config.model.use_ratings:
        dummy["ratings"] = np.zeros((dummy_bs, config.model.max_sequence_length), dtype=np.int32)
    if config.model.history_profile not in (None, "none"):
        dummy["old_ids"] = np.zeros((dummy_bs, max(1, config.dataset.history_profile_len)), dtype=np.int32)
    model(dummy, training=True)
    model.load_weights(model_path)

    test_factory = make_data_factory(config, data_dir, "test")
    steps = (
        max(1, max_eval_users // test_factory.batch_size)
        if max_eval_users is not None
        else None
    )
    test_ds = test_factory.make()
    if num_devices > 1:
        # Pad final partial batch to batch_size with sample_weight=0.0 instead of dropping users.
        test_ds = _pad_dataset_to_batch_size(test_ds, test_factory.batch_size)

    item_buckets = None
    probs_path = Path(data_dir) / "item_probs.npy"
    if probs_path.exists():
        from hstu_rec.slices import popularity_buckets
        item_buckets = popularity_buckets(np.load(probs_path))
    results = evaluate(model, test_ds, steps=steps, item_buckets=item_buckets)

    print(f"Test users evaluated : {results['n_users']}")
    print(f"HR@10                : {results['hr@10']:.4f}")
    print(f"NDCG@10              : {results['ndcg@10']:.4f}")
    print_slices(results, item_buckets)


def print_slices(results: dict, item_buckets=None) -> None:
    """Print per-slice metrics (lines start with 'SLICE' so log parsers can grep them)."""
    import numpy as np

    slices = results.get("slices")
    if not slices:
        print("SLICE metrics unavailable (multi-device eval path).")
        return
    n_total = max(results["n_users"], 1)
    if item_buckets is not None:
        counts = np.bincount(np.asarray(item_buckets), minlength=4)
        print(
            "SLICE item buckets = equal thirds of training interactions; "
            f"#POIs head={counts[1]:,} torso={counts[2]:,} tail={counts[3]:,}"
        )
    for name, m in slices.items():
        share = 100.0 * m["n_users"] / n_total
        print(
            f"SLICE {name:<16} users={m['n_users']:>9,} ({share:5.1f}%)  "
            f"HR@10={m['hr@10']:.4f}  NDCG@10={m['ndcg@10']:.4f}"
        )
