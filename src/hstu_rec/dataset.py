from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable

import yaml


@dataclasses.dataclass
class DatasetConfig:
    name: str
    review_url: str = ""
    min_interactions: int = 5
    meta_url: str | None = None
    format: str = "amazon_2023"
    states: list[str] | None = None
    num_train_shards: int = 1
    max_geo_cells: int = 65536
    tfrecord_compression: str = ""
    train_windows: int = 1  # >1: also train on older windows of long histories
    history_profile_len: int = 0  # >0: store this many pre-window visits as `old_ids`


@dataclasses.dataclass
class ModelConfig:
    vocab_size: int | None
    max_sequence_length: int
    model_dim: int
    num_heads: int
    num_layers: int
    dropout: float
    learning_rate: float
    use_timestamps: bool = False
    use_item_metadata: bool = False
    use_ratings: bool = False
    use_title_embeddings: bool = False
    use_spatial_bias: bool = False
    use_periodic_time: bool = False
    use_candidate_distance_bias: bool = False
    use_candidate_category_bias: bool = False
    use_neighbor_context: bool = False
    neighbor_context_k: int = 8
    use_semantic_ids: bool = False
    semantic_id_levels: int = 3
    semantic_id_codebook_size: int = 256
    semantic_id_aux_weight: float = 0.0
    use_gated_fusion: bool = False
    history_profile: str = "none"  # none | sid | embedding: summary of pre-window visits
    item_embedding_mode: str = "flat"  # flat | low_rank | sid_hybrid (Track A3 compression)
    item_embedding_dim: int = 32  # inner rank for low_rank or per-table dim for sid_hybrid
    item_hash_buckets: int = 131072  # hash buckets per residual table for sid_hybrid
    use_target_time: bool = False  # post-HSTU query-time conditioning (hour, dow, delta since last)
    use_rich_metadata: bool = False  # top-3 multi-category pooling + explicit avg_rating & log(reviews)
    exclude_emb_weight_decay: bool = False  # exclude embedding/bias tables from AdamW weight decay
    history_local_time: bool = False  # history hour/dow in per-visit local solar time (lon offset)
    target_time_use_delta: bool = True  # TargetTimeConditioner uses log-bucketed (target_ts - last_ts)


@dataclasses.dataclass
class TrainingConfig:
    batch_size: int
    train_steps: int
    steps_per_eval: int
    steps_per_loop: int
    model_dir: str
    num_sampled: int = 10000
    use_in_batch_negatives: bool = False
    num_geo_negatives: int = 0
    geo_loss_weight: float = 0.0
    mixed_precision: str | None = None
    steps_per_execution: int = 1
    eval_batch_size: int | None = None
    shard_embeddings: bool = False
    eval_exclude_seen: bool = False  # checkpoint fast val on exclude-seen NDCG@10 (0%-repeat datasets)
    mask_same_user_in_batch: bool = False  # don't use a user's own last target as an in-batch negative


@dataclasses.dataclass
class Config:
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig


@dataclasses.dataclass
class TFRecordDataFactory:
    """Builds a tf.data.Dataset from a TFRecord file for a given split.

    TensorFlow is imported lazily inside make() so this module stays
    importable on machines without TF installed.
    """

    path: str
    batch_size: int
    max_sequence_length: int
    is_training: bool
    drop_remainder: bool | None = None
    compression_type: str = ""
    history_profile_len: int = 0
    include_target_time: bool = False

    def make(self) -> "tf.data.Dataset":
        import tensorflow as tf  # lazy import

        files = tf.data.Dataset.list_files(self.path, shuffle=self.is_training)
        compression = self.compression_type or None
        if self.is_training:
            n_files = max(1, len(tf.io.gfile.glob(self.path)))
            cycle_len = min(64, n_files)
            options = tf.data.Options()
            options.experimental_deterministic = False
            ds = (
                files.repeat()
                .interleave(
                    lambda f: tf.data.TFRecordDataset(f, compression_type=compression),
                    cycle_length=cycle_len,
                    block_length=1,
                    num_parallel_calls=tf.data.AUTOTUNE,
                    deterministic=False,
                )
                .with_options(options)
                .shuffle(buffer_size=50_000)
            )
        else:
            ds = tf.data.TFRecordDataset(
                files,
                compression_type=compression,
                num_parallel_reads=tf.data.AUTOTUNE,
            )
        drop_rem = self.is_training if self.drop_remainder is None else self.drop_remainder
        parse_batch = parse_tfrecord_batch_fn(
            self.max_sequence_length,
            is_training=self.is_training,
            history_profile_len=self.history_profile_len,
            include_target_time=self.include_target_time,
        )
        return (
            ds.batch(self.batch_size, drop_remainder=drop_rem)
            .map(parse_batch, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )


def parse_tfrecord_batch_fn(
    max_sequence_length: int,
    is_training: bool = False,
    history_profile_len: int = 0,
    include_target_time: bool = False,
) -> Callable:
    """Return a function that vector-deserialises a batch of TFRecord examples.

    ``history_profile_len > 0`` also parses ``old_ids``: the most recent visits *before*
    the example's input window (left-padded with 0), used for long-term history profiles.
    ``include_target_time=True`` also parses ``target_timestamps`` (train) or ``target_timestamp``
    (eval) with zero defaults for backwards compatibility with older TFRecords.
    """
    import tensorflow as tf  # lazy import

    target_key = "target_ids" if is_training else "target_id"
    target_shape = [max_sequence_length] if is_training else [1]
    feature_spec = {
        "input_ids":  tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "timestamps": tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "ratings":    tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        target_key:   tf.io.FixedLenFeature(target_shape, tf.int64),
    }
    if history_profile_len > 0:
        feature_spec["old_ids"] = tf.io.FixedLenFeature([history_profile_len], tf.int64)
    if include_target_time:
        if is_training:
            feature_spec["target_timestamps"] = tf.io.FixedLenFeature(
                [max_sequence_length], tf.int64, default_value=[0] * max_sequence_length
            )
        else:
            feature_spec["target_timestamp"] = tf.io.FixedLenFeature(
                [1], tf.int64, default_value=[0]
            )

    def _parse_batch(serialized_batch: "tf.Tensor"):
        parsed = tf.io.parse_example(serialized_batch, feature_spec)
        input_ids  = tf.cast(parsed["input_ids"],  tf.int32)
        timestamps = tf.cast(parsed["timestamps"], tf.int32)
        ratings    = tf.cast(parsed["ratings"],    tf.int32)
        if is_training:
            target = tf.cast(parsed["target_ids"], tf.int32)
        else:
            target = tf.cast(tf.squeeze(parsed["target_id"], axis=-1), tf.int32)
        x = {"input_ids": input_ids, "timestamps": timestamps, "ratings": ratings}
        if history_profile_len > 0:
            x["old_ids"] = tf.cast(parsed["old_ids"], tf.int32)
        if include_target_time:
            if is_training:
                x["target_timestamps"] = tf.cast(parsed["target_timestamps"], tf.int32)
            else:
                x["target_timestamps"] = tf.cast(tf.squeeze(parsed["target_timestamp"], axis=-1), tf.int32)
        return x, target

    return _parse_batch


def parse_tfrecord_fn(max_sequence_length: int, is_training: bool = False) -> Callable:
    """Return a function that deserialises one TFRecord example.

    Args:
        max_sequence_length: Fixed sequence length of ``input_ids`` and ``timestamps``.
        is_training: If True, parses sequence-level ``target_ids`` of shape
            ``[max_sequence_length]`` for all-position causal loss.
            If False, parses scalar ``target_id`` for leave-last-out eval/test.

    Returns:
        fn(serialized) -> ({"input_ids": int32[max_seq_len],
                            "timestamps": int32[max_seq_len]},
                           int32[max_seq_len] if is_training else int32[])
    """
    import tensorflow as tf  # lazy import

    target_key = "target_ids" if is_training else "target_id"
    target_shape = [max_sequence_length] if is_training else [1]
    feature_spec = {
        "input_ids":  tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "timestamps": tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "ratings":    tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        target_key:   tf.io.FixedLenFeature(target_shape, tf.int64),
    }

    def _parse(serialized: "tf.Tensor"):
        parsed = tf.io.parse_single_example(serialized, feature_spec)
        input_ids  = tf.cast(parsed["input_ids"],  tf.int32)
        timestamps = tf.cast(parsed["timestamps"], tf.int32)
        ratings    = tf.cast(parsed["ratings"],    tf.int32)
        if is_training:
            target = tf.cast(parsed["target_ids"], tf.int32)
        else:
            target = tf.cast(tf.squeeze(parsed["target_id"], axis=0), tf.int32)
        return {"input_ids": input_ids, "timestamps": timestamps, "ratings": ratings}, target

    return _parse


def make_data_factory(config: Config, data_dir: str, split: str) -> TFRecordDataFactory:
    """Construct a TFRecordDataFactory for the given split.

    Automatically matches sharded ``train-*.tfrecord`` files when present.
    """
    base = Path(data_dir)
    if split == "train" and (
        config.dataset.num_train_shards > 1 or any(base.glob("train-*.tfrecord"))
    ):
        path = f"{data_dir}/train-*.tfrecord"
    else:
        path = f"{data_dir}/{split}.tfrecord"
    bs = (
        config.training.batch_size
        if split == "train"
        else (config.training.eval_batch_size or config.training.batch_size)
    )
    return TFRecordDataFactory(
        path=path,
        batch_size=bs,
        max_sequence_length=config.model.max_sequence_length,
        is_training=(split == "train"),
        compression_type=config.dataset.tfrecord_compression,
        history_profile_len=config.dataset.history_profile_len,
        include_target_time=config.model.use_target_time,
    )


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p) as f:
        raw = yaml.safe_load(f)
    return Config(
        dataset=DatasetConfig(**raw["dataset"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
    )
