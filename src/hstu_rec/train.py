"""Training CLI for the HSTU recommender.

Model layers, losses, and ``build_model`` live in ``layers.py``, ``losses.py``,
and ``model.py``; this module keeps lazy imports for fast CLI startup and
re-exports ``build_model``, ``LastNonPaddingToken``, and ``_sampled_softmax_loss``
for backwards compatibility.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def __getattr__(name: str):
    if name == "build_model":
        from hstu_rec.model import build_model
        return build_model
    if name == "LastNonPaddingToken":
        from hstu_rec.layers import LastNonPaddingToken
        return LastNonPaddingToken
    if name == "_sampled_softmax_loss":
        from hstu_rec.losses import sampled_softmax_loss
        return sampled_softmax_loss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def setup_distribution(config) -> int:
    """Configure Keras 3 multi-device distribution (ModelParallel or DataParallel) if >1 device."""
    import keras

    devices = keras.distribution.list_devices()
    if len(devices) <= 1:
        return 1
    num_devices = len(devices)
    if config.training.shard_embeddings:
        mesh = keras.distribution.DeviceMesh(
            shape=(num_devices,), axis_names=["model"], devices=devices
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        # Shard large 2D lookup tables along last axis (all divisible by 2/4/8)
        layout_map[".*item_embedding/embeddings"] = (None, "model")
        layout_map[".*title_embs"] = (None, "model")
        layout_map[".*geo_neighbors"] = (None, "model")
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map, batch_dim_name="model")
        )
        print(f"Enabled ModelParallel (sharded embeddings + data-parallel batch) across {num_devices} devices: {devices}")
    else:
        keras.distribution.set_distribution(
            keras.distribution.DataParallel(devices=devices)
        )
        print(f"Enabled DataParallel across {num_devices} devices: {devices}")
    return num_devices


def main(
    config_path: str | None = None,
    data_dir: str | None = None,
    max_epochs: int | None = None,
) -> None:
    """CLI entry point for training."""
    if config_path is None or data_dir is None:
        parser = argparse.ArgumentParser(description="Train HSTU recommender")
        parser.add_argument("--config", required=True, help="Path to YAML config")
        parser.add_argument("--data", required=True, help="Directory with TFRecords")
        args = parser.parse_args()
        config_path = args.config
        data_dir = args.data

    import keras
    import numpy as np
    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.model import build_model

    config = load_config(config_path)

    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
        print(f"Mixed precision policy: {config.training.mixed_precision}")

    num_devices = setup_distribution(config)

    vocab_size_path = Path(data_dir) / "vocab_size.txt"
    if not vocab_size_path.exists():
        raise FileNotFoundError(
            f"vocab_size.txt not found in {data_dir}. Run preprocess first."
        )
    vocab_size = int(vocab_size_path.read_text().strip())

    item_probs = None
    probs_path = Path(data_dir) / "item_probs.npy"
    if config.training.use_in_batch_negatives:
        if probs_path.exists():
            item_probs = np.load(probs_path)
        else:
            print(
                f"WARNING: use_in_batch_negatives=True but {probs_path} not found; "
                "log-Q popularity correction disabled."
            )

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
        from hstu_rec.preprocess.semantic_ids import load_or_build_semantic_ids, write_semantic_ids
        sid_arr = load_or_build_semantic_ids(
            data_dir=data_dir,
            item_metadata=item_metadata,
            title_embeddings=title_embeddings,
            num_levels=config.model.semantic_id_levels,
            codebook_size=config.model.semantic_id_codebook_size,
            vocab_size=vocab_size,
        )
        os.makedirs(config.training.model_dir, exist_ok=True)
        write_semantic_ids(config.training.model_dir, sid_arr)

    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
        use_timestamps=config.model.use_timestamps,
        train_steps=config.training.train_steps,
        use_in_batch_negatives=config.training.use_in_batch_negatives,
        item_probs=item_probs,
        item_metadata=item_metadata,
        use_ratings=config.model.use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=config.model.use_spatial_bias,
        use_periodic_time=config.model.use_periodic_time,
        use_candidate_distance_bias=config.model.use_candidate_distance_bias,
        num_geo_negatives=config.training.num_geo_negatives,
        geo_loss_weight=config.training.geo_loss_weight,
        steps_per_execution=config.training.steps_per_execution,
        semantic_ids=sid_arr if config.model.use_semantic_ids else None,
        semantic_codebook_size=config.model.semantic_id_codebook_size,
        semantic_id_aux_weight=config.model.semantic_id_aux_weight,
        use_gated_fusion=config.model.use_gated_fusion,
        history_profile=config.model.history_profile,
        profile_semantic_ids=sid_arr if config.model.history_profile == "sid" else None,
    )

    train_ds = make_data_factory(config, data_dir, "train").make()
    val_factory = make_data_factory(config, data_dir, "val")
    if num_devices > 1:
        # DataParallel requires every batch dim to be divisible by num_devices
        val_factory.drop_remainder = True
    val_ds = val_factory.make()

    os.makedirs(config.training.model_dir, exist_ok=True)
    weights_path = os.path.join(config.training.model_dir, "model.weights.h5")

    total_epochs = max(1, config.training.train_steps // config.training.steps_per_loop)
    epochs = min(total_epochs, max_epochs) if max_epochs is not None else total_epochs

    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=config.training.steps_per_loop,
        epochs=epochs,
        validation_steps=config.training.steps_per_eval,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                filepath=weights_path,
                save_best_only=True,
                save_weights_only=True,
                monitor="val_ndcg_at_10",
                mode="max",
            ),
        ],
    )
    print(f"Training complete. Weights saved to {weights_path}")
