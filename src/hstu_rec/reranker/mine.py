"""Stage-1 Top-K candidate mining and Stage-2 TFRecord I/O.

Mines Top-K unseen candidates and 5 decomposed Stage-1 score components from a frozen
Stage-1 ``HSTURecommender`` checkpoint. To prevent in-sample overfitting leakage, Stage-2
training data should be mined strictly from out-of-sample ``val.tfrecord`` rows that
Stage-1 never trained on (e.g. ``val[32_000:]`` on US or ``val[20_000:]`` on NY).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import keras
import numpy as np

from hstu_rec.reranker.features import NUM_STAGE1_SCORES
from hstu_rec.spatial import _chord_dist_km


def decomposed_stage1_scores(model, inputs: dict, norm_table, user_emb, cand_ids):
    """Compute exact 5-component Stage-1 logits ``(B, K, 5)`` for candidate IDs ``(B, K)``.

    Components: ``[cos_logit, item_bias (+ cand_cat_bias), dist_last, dist_centroid, dist_min_hist]``.
    Their sum along ``axis=-1`` matches ``model.score_with_table(inputs, norm_table)[cand_ids]``.
    """
    cand_ids_i = keras.ops.cast(cand_ids, "int32")
    cand_emb = keras.ops.cast(keras.ops.take(norm_table, cand_ids_i, axis=0), "float32")  # (B, K, D)
    u = keras.ops.cast(user_emb, "float32")                                               # (B, D)
    temp = keras.ops.cast(model.temperature, "float32")
    cos_logit = keras.ops.sum(keras.ops.expand_dims(u, axis=1) * cand_emb, axis=-1) / temp

    bias_part = keras.ops.cast(keras.ops.take(model.item_bias, cand_ids_i, axis=0), "float32")
    if getattr(model, "cand_cat_bias", None) is not None:
        cat_vecs = model.cand_cat_bias.precompute_user_vecs(u)
        bias_part = bias_part + keras.ops.cast(
            model.cand_cat_bias.score_per_pos(cand_ids_i, cat_vecs), "float32"
        )

    zeros = keras.ops.zeros_like(cos_logit)
    dist_last = zeros
    dist_cent = zeros
    dist_min = zeros
    cdb = getattr(model, "cand_dist_bias", None)
    if cdb is not None:
        seq_ids = keras.ops.cast(inputs["input_ids"], "int32")
        mask = keras.ops.not_equal(seq_ids, 0)
        seq_len = keras.ops.shape(seq_ids)[1]
        pos = keras.ops.arange(seq_len, dtype="int32")
        last_idx = keras.ops.argmax(
            keras.ops.where(mask, pos, keras.ops.full_like(pos, -1)), axis=1
        )
        last_ids = keras.ops.squeeze(
            keras.ops.take_along_axis(seq_ids, keras.ops.expand_dims(last_idx, axis=-1), axis=1),
            axis=1,
        )
        dist_t, cent_t, min_t = cdb.precompute_user_tables(u)

        p2 = keras.ops.take(cdb._pts, cand_ids_i, axis=0)                                 # (B, K, 3)
        v2 = keras.ops.take(cdb._valid, cand_ids_i, axis=0)                               # (B, K)

        p1 = keras.ops.expand_dims(keras.ops.take(cdb._pts, last_ids, axis=0), axis=1)    # (B, 1, 3)
        v1 = keras.ops.expand_dims(keras.ops.take(cdb._valid, last_ids, axis=0), axis=1)  # (B, 1)
        b_last = cdb._buckets_from_pts(p1, v1, p2, v2)
        dist_last = cdb._lookup_bias(cdb._dist_w, cdb._user_dist_proj, b_last, user_emb=u, table=dist_t)

        cpts_2d, cv_2d = cdb.prefix_centroids(seq_ids)
        cb = cdb._buckets_from_pts(
            keras.ops.expand_dims(cpts_2d[:, -1, :], axis=1),
            keras.ops.expand_dims(cv_2d[:, -1], axis=1),
            p2,
            v2,
        )
        dist_cent = cdb._lookup_bias(
            cdb._centroid_dist_w, cdb._user_centroid_proj, cb, user_emb=u, table=cent_t
        )

        # Min distance from each candidate to any valid history item in seq_ids: (B, K, L)
        h_pts = keras.ops.take(cdb._pts, seq_ids, axis=0)                                 # (B, L, 3)
        h_v = keras.ops.logical_and(mask, keras.ops.take(cdb._valid, seq_ids, axis=0))    # (B, L)
        d_all = _chord_dist_km(
            keras.ops.expand_dims(p2, axis=2), keras.ops.expand_dims(h_pts, axis=1)
        )
        d_masked = keras.ops.where(
            keras.ops.expand_dims(h_v, axis=1), d_all, keras.ops.full_like(d_all, 1e9)
        )
        min_d = keras.ops.min(d_masked, axis=-1)
        min_v = keras.ops.logical_and(keras.ops.less(min_d, 1e8), v2)
        mb = cdb._buckets_from_dist(min_d, min_v)
        dist_min = cdb._lookup_bias(cdb._min_dist_w, cdb._user_min_dist_proj, mb, user_emb=u, table=min_t)

    return keras.ops.stack([cos_logit, bias_part, dist_last, dist_cent, dist_min], axis=-1)


def retrieve_top_k_with_scores(
    stage1_model,
    inputs: dict,
    norm_table,
    *,
    k: int = 256,
    exclude_seen: bool = True,
):
    """Run Stage-1 full-catalog retrieval and return ``(cand_ids (B, K), stage1_scores (B, K, 5))``."""
    user_emb = stage1_model.encode_user(inputs, training=False)
    logits = stage1_model.score_with_table(inputs, norm_table, user_emb=user_emb)
    if exclude_seen:
        seen_ids = (
            keras.ops.concatenate([inputs["input_ids"], inputs["old_ids"]], axis=1)
            if "old_ids" in inputs
            else inputs["input_ids"]
        )
        if keras.backend.backend() == "jax":
            import jax.numpy as jnp

            row_idx = jnp.arange(logits.shape[0])[:, None]
            logits = logits.at[row_idx, seen_ids].set(-1e9)
        else:
            logits_np = np.array(logits, copy=True)
            seen_np = np.asarray(seen_ids, dtype=np.int32)
            for r in range(logits_np.shape[0]):
                s_row = seen_np[r]
                s_row = s_row[(s_row > 0) & (s_row < logits_np.shape[1])]
                logits_np[r, s_row] = -1e9
            logits = keras.ops.convert_to_tensor(logits_np, dtype="float32")

    k_eff = min(int(k), int(logits.shape[-1]) - 1)
    if keras.backend.backend() == "jax":
        import jax

        _, cand_ids = jax.lax.top_k(logits, k_eff)
    else:
        logits_np = np.asarray(logits)
        top_idx = np.argpartition(-logits_np, k_eff, axis=-1)[:, :k_eff]
        row_ar = np.arange(logits_np.shape[0])[:, None]
        order = np.argsort(-logits_np[row_ar, top_idx], axis=-1)
        cand_ids = keras.ops.convert_to_tensor(top_idx[row_ar, order].astype(np.int32))

    s1_scores = decomposed_stage1_scores(stage1_model, inputs, norm_table, user_emb, cand_ids)
    return cand_ids, s1_scores


def parse_stage2_batch_fn(
    k_candidates: int = 256,
    max_sequence_length: int = 50,
    history_profile_len: int = 0,
) -> Callable:
    """Return a vectorised TFRecord batch parser for Stage-2 mined candidate examples."""
    import tensorflow as tf

    spec = {
        "input_ids": tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "timestamps": tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "ratings": tf.io.FixedLenFeature([max_sequence_length], tf.int64),
        "target_timestamp": tf.io.FixedLenFeature([1], tf.int64, default_value=[0]),
        "cand_ids": tf.io.FixedLenFeature([k_candidates], tf.int64),
        "stage1_scores": tf.io.FixedLenFeature([k_candidates * NUM_STAGE1_SCORES], tf.float32),
        "target_pos": tf.io.FixedLenFeature([1], tf.int64),
        "target_id": tf.io.FixedLenFeature([1], tf.int64),
    }
    if history_profile_len > 0:
        spec["old_ids"] = tf.io.FixedLenFeature([history_profile_len], tf.int64)

    def _parse(serialized_batch):
        p = tf.io.parse_example(serialized_batch, spec)
        x = {
            "input_ids": tf.cast(p["input_ids"], tf.int32),
            "timestamps": tf.cast(p["timestamps"], tf.int32),
            "ratings": tf.cast(p["ratings"], tf.int32),
            "target_timestamps": tf.cast(tf.squeeze(p["target_timestamp"], axis=-1), tf.int32),
            "cand_ids": tf.cast(p["cand_ids"], tf.int32),
            "stage1_scores": tf.reshape(
                tf.cast(p["stage1_scores"], tf.float32),
                [-1, k_candidates, NUM_STAGE1_SCORES],
            ),
        }
        if history_profile_len > 0:
            x["old_ids"] = tf.cast(p["old_ids"], tf.int32)
        y = tf.cast(tf.squeeze(p["target_pos"], axis=-1), tf.int32)
        return x, y

    return _parse


def make_stage2_dataset(
    tfrecord_paths: str | Path | list[str | Path],
    *,
    batch_size: int,
    k_candidates: int = 256,
    max_sequence_length: int = 50,
    history_profile_len: int = 0,
    compression: str = "GZIP",
    is_training: bool = False,
    drop_remainder: bool | None = None,
    shuffle_buffer: int = 20_000,
):
    """Build a ``tf.data.Dataset`` yielding ``(inputs_dict, target_pos)`` batches."""
    import tensorflow as tf

    files = (
        [str(tfrecord_paths)]
        if isinstance(tfrecord_paths, (str, Path))
        else [str(p) for p in tfrecord_paths]
    )
    ds = tf.data.TFRecordDataset(files, compression_type=compression, num_parallel_reads=tf.data.AUTOTUNE)
    if is_training:
        ds = ds.repeat().shuffle(shuffle_buffer)
    drop_rem = is_training if drop_remainder is None else drop_remainder
    parse = parse_stage2_batch_fn(
        k_candidates=k_candidates,
        max_sequence_length=max_sequence_length,
        history_profile_len=history_profile_len,
    )
    return ds.batch(batch_size, drop_remainder=drop_rem).map(parse, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def _serialize_stage2_example(
    *,
    input_ids: np.ndarray,
    timestamps: np.ndarray,
    ratings: np.ndarray,
    target_timestamp: int,
    cand_ids: np.ndarray,
    stage1_scores: np.ndarray,
    target_pos: int,
    target_id: int,
    old_ids: np.ndarray | None = None,
) -> bytes:
    import tensorflow as tf

    feats = {
        "input_ids": tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids.tolist())),
        "timestamps": tf.train.Feature(int64_list=tf.train.Int64List(value=timestamps.tolist())),
        "ratings": tf.train.Feature(int64_list=tf.train.Int64List(value=ratings.tolist())),
        "target_timestamp": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(target_timestamp)])),
        "cand_ids": tf.train.Feature(int64_list=tf.train.Int64List(value=cand_ids.tolist())),
        "stage1_scores": tf.train.Feature(
            float_list=tf.train.FloatList(value=stage1_scores.astype(np.float16).astype(np.float32).reshape(-1).tolist())
        ),
        "target_pos": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(target_pos)])),
        "target_id": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(target_id)])),
    }
    if old_ids is not None:
        feats["old_ids"] = tf.train.Feature(int64_list=tf.train.Int64List(value=old_ids.tolist()))
    return tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString()


def mine_split(
    stage1_model,
    ds,
    output_path: str | Path,
    *,
    norm_table=None,
    k: int = 256,
    skip_users: int = 0,
    max_users: int | None = None,
    keep_only_hits: bool = False,
    exclude_seen: bool = True,
    compression: str = "GZIP",
) -> dict:
    """Stream Stage-1 eval split, retrieve Top-K candidates + 5-term scores, write Stage-2 TFRecord."""
    import jax
    import tensorflow as tf
    from hstu_rec.evaluate import _precompute_norm_table_chunked

    if norm_table is None:
        norm_table = _precompute_norm_table_chunked(stage1_model)

    all_vars = list(stage1_model.trainable_variables) + list(stage1_model.non_trainable_variables)
    var_values = [v.value for v in all_vars]
    dist = keras.distribution.distribution()

    def _shard(arr):
        if dist is None:
            return arr
        return keras.distribution.distribute_tensor(arr, dist.get_data_layout(arr.shape))

    @jax.jit
    def mine_step(inputs, table, v_vals):
        with keras.StatelessScope(state_mapping=list(zip(all_vars, v_vals))):
            return retrieve_top_k_with_scores(
                stage1_model, inputs, table, k=k, exclude_seen=exclude_seen
            )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer_opts = tf.io.TFRecordOptions(compression_type=compression) if compression else None

    seen_users = 0
    processed = 0
    written = 0
    hits_k = 0
    hits_10 = 0
    t0 = time.perf_counter()

    with tf.io.TFRecordWriter(str(out_path), options=writer_opts) as writer:
        for batch_x, batch_y in ds:
            b_size = int(batch_y.shape[0])
            if seen_users + b_size <= skip_users:
                seen_users += b_size
                continue
            start_in_batch = max(0, skip_users - seen_users)
            seen_users += b_size

            x_np = {key: np.asarray(val) for key, val in batch_x.items()}
            y_np = np.asarray(batch_y, dtype=np.int32)
            x_dev = {key: _shard(val) for key, val in x_np.items()}
            cand_d, scores_d = mine_step(x_dev, norm_table, var_values)
            cand_np = np.asarray(cand_d, dtype=np.int32)
            scores_np = np.asarray(scores_d, dtype=np.float32)

            end_in_batch = b_size
            if max_users is not None:
                remaining = max_users - processed
                if remaining <= 0:
                    break
                end_in_batch = min(end_in_batch, start_in_batch + remaining)

            has_old = "old_ids" in x_np
            has_tts = "target_timestamps" in x_np
            for i in range(start_in_batch, end_in_batch):
                tgt = int(y_np[i])
                matches = np.flatnonzero(cand_np[i] == tgt)
                tgt_pos = int(matches[0]) if len(matches) > 0 else -1
                processed += 1
                if tgt_pos >= 0:
                    hits_k += 1
                    if tgt_pos < 10:
                        hits_10 += 1
                if keep_only_hits and tgt_pos < 0:
                    continue
                writer.write(
                    _serialize_stage2_example(
                        input_ids=x_np["input_ids"][i],
                        timestamps=x_np["timestamps"][i],
                        ratings=x_np["ratings"][i],
                        target_timestamp=int(x_np["target_timestamps"][i]) if has_tts else 0,
                        cand_ids=cand_np[i],
                        stage1_scores=scores_np[i],
                        target_pos=tgt_pos,
                        target_id=tgt,
                        old_ids=x_np["old_ids"][i] if has_old else None,
                    )
                )
                written += 1

            if max_users is not None and processed >= max_users:
                break
            if processed > 0 and processed % 32_000 < b_size:
                print(
                    f"  mine progress ({out_path.name}): {processed:,} users, "
                    f"written={written:,}, recall@{k}={hits_k / max(processed, 1):.4f} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    stats = {
        "output": str(out_path),
        "processed_users": processed,
        "written_examples": written,
        "k_candidates": int(k),
        "stage1_recall_at_k": round(hits_k / max(processed, 1), 5),
        "stage1_hr_at_10": round(hits_10 / max(processed, 1), 5),
        "keep_only_hits": bool(keep_only_hits),
        "seconds": round(dt, 1),
    }
    print(f"Mined {out_path.name}: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Stage-1 Top-K candidates for Stage-2 reranking")
    parser.add_argument("--config", required=True, help="Stage-1 YAML config")
    parser.add_argument("--data", required=True, help="Stage-1 preprocessed data directory")
    parser.add_argument("--stage1-model", required=True, help="Stage-1 .weights.h5 checkpoint")
    parser.add_argument("--out", required=True, help="Output directory for Stage-2 TFRecords & norm_table")
    parser.add_argument("--k", type=int, default=256, help="Candidates per user")
    parser.add_argument("--val-users", type=int, default=32_000, help="Leading val users reserved for Stage-2 val")
    parser.add_argument("--train-users", type=int, default=1_000_000, help="Out-of-sample val users mined for Stage-2 train")
    parser.add_argument("--test-users", type=int, default=250_000, help="Test users mined for Stage-2 eval")
    args = parser.parse_args()

    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.evaluate import _precompute_norm_table_chunked
    from hstu_rec.model import build_model_from_config
    from hstu_rec.train import setup_distribution

    config = load_config(args.config)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
    num_devices = setup_distribution(config)
    stage1 = build_model_from_config(config, args.data, for_eval=True, weights_path=args.stage1_model)
    norm_table = _precompute_norm_table_chunked(stage1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist frozen Stage-1 normalized item embeddings once so Stage-2 trains standalone.
    # Cast via float32 first so JAX bfloat16 converts cleanly to NumPy float16.
    norm_f16 = np.asarray(keras.ops.cast(norm_table, "float32"), dtype=np.float16)
    np.save(out_dir / "stage1_norm_table.npy", norm_f16)
    print(f"Saved stage1_norm_table.npy ({norm_f16.shape})", flush=True)

    def _make_ds(split: str):
        f = make_data_factory(config, args.data, split)
        if num_devices > 1:
            f.drop_remainder = True
        return f.make()

    summary = {}
    if args.val_users > 0:
        summary["val"] = mine_split(
            stage1, _make_ds("val"), out_dir / "stage2_val.tfrecord",
            norm_table=norm_table, k=args.k, skip_users=0, max_users=args.val_users,
            keep_only_hits=False, exclude_seen=True,
        )
    if args.train_users > 0:
        summary["train"] = mine_split(
            stage1, _make_ds("val"), out_dir / "stage2_train.tfrecord",
            norm_table=norm_table, k=args.k, skip_users=args.val_users, max_users=args.train_users,
            keep_only_hits=True, exclude_seen=True,
        )
    if args.test_users > 0:
        summary["test"] = mine_split(
            stage1, _make_ds("test"), out_dir / "stage2_test.tfrecord",
            norm_table=norm_table, k=args.k, skip_users=0, max_users=args.test_users,
            keep_only_hits=False, exclude_seen=True,
        )
    (out_dir / "mine_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
