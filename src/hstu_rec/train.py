"""Training CLI for the HSTU recommender.

Model layers, losses, and ``build_model`` live in ``layers.py``, ``losses.py``,
and ``model.py``; this module keeps lazy imports for fast CLI startup and
re-exports ``build_model``, ``LastNonPaddingToken``, and ``_sampled_softmax_loss``
for backwards compatibility.
"""
from __future__ import annotations

import argparse
import os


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
    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.model import build_model_from_config

    config = load_config(config_path)

    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
        print(f"Mixed precision policy: {config.training.mixed_precision}")

    num_devices = setup_distribution(config)
    model = build_model_from_config(config, data_dir, for_eval=False)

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

    # For large catalogues (>500k POIs) or exclude-seen checkpointing on JAX, evaluate
    # validation once per epoch via chunked precomputed-table scoring (0 KB MLIR capture).
    use_fast_val = (
        (model._vocab_size > 500_000 or config.training.eval_exclude_seen)
        and keras.backend.backend() == "jax"
        and config.training.steps_per_eval > 0
    )
    callbacks: list[keras.callbacks.Callback] = []
    if use_fast_val:
        import time
        from hstu_rec.evaluate import _evaluate_with_precomputed_table

        use_no_seen = bool(config.training.eval_exclude_seen)

        class _PrecomputedValCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                t0 = time.perf_counter()
                res = _evaluate_with_precomputed_table(
                    self.model, val_ds, steps=config.training.steps_per_eval
                )
                dt = time.perf_counter() - t0
                if logs is not None:
                    logs["val_hr_at_10"] = res["hr@10_no_seen"] if use_no_seen else res["hr@10"]
                    logs["val_ndcg_at_10"] = res["ndcg@10_no_seen"] if use_no_seen else res["ndcg@10"]
                    logs["val_hr_at_10_raw"] = res["hr@10"]
                    logs["val_ndcg_at_10_raw"] = res["ndcg@10"]
                print(
                    f"Epoch {epoch + 1}/{epochs} fast val ({res['n_users']:,} users, {dt:.1f}s): "
                    f"raw hr={res['hr@10']:.4f} ndcg={res['ndcg@10']:.4f} | "
                    f"no_seen hr={res['hr@10_no_seen']:.4f} ndcg={res['ndcg@10_no_seen']:.4f} "
                    f"(seen_top1={res['seen_top1_rate']*100:.1f}%)",
                    flush=True,
                )

        callbacks.append(_PrecomputedValCallback())

    callbacks.append(
        keras.callbacks.ModelCheckpoint(
            filepath=weights_path,
            save_best_only=True,
            save_weights_only=True,
            monitor="val_ndcg_at_10",
            mode="max",
        )
    )

    model.fit(
        train_ds,
        validation_data=None if use_fast_val else val_ds,
        steps_per_epoch=config.training.steps_per_loop,
        epochs=epochs,
        validation_steps=None if use_fast_val else config.training.steps_per_eval,
        callbacks=callbacks,
    )
    print(f"Training complete. Weights saved to {weights_path}")
