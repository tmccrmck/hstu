from __future__ import annotations

from pathlib import Path

import pandas as pd


def window_bounds(n: int, max_seq_len: int, max_windows: int = 1) -> list[tuple[int, int]]:
    """Slices ``[start, end)`` of a length-``n`` training sequence, one per training example.

    Each window holds up to ``max_seq_len + 1`` items (inputs ``w[:-1]``, targets ``w[1:]``).
    Window 0 is the most recent (identical to the single-window behaviour); window ``k``
    ends where window ``k-1``'s targets begin, so every target appears exactly once.
    Windows with fewer than 2 items are skipped.
    """
    bounds = []
    end = n
    for _ in range(max(1, max_windows)):
        start = max(0, end - max_seq_len - 1)
        if end - start < 2:
            break
        bounds.append((start, end))
        end -= max_seq_len
        if start == 0:
            break
    return bounds


def _pad_left(seq: list[int], max_len: int) -> list[int]:
    """Left-pad sequence with zeros to max_len, or truncate from the left."""
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


def write_tfrecords(df: pd.DataFrame, max_seq_len: int, output_dir: str | Path) -> None:
    """Write train/val/test TFRecords and metadata from a filtered review DataFrame.

    Leave-last-out split per user:
      - test:  input = last max_seq_len items of sequence[:-1], target = sequence[-1]
      - val:   input = last max_seq_len items of sequence[:-2], target = sequence[-2]
      - train: single autoregressive sequence per user over sequence[:-2]:
               input_ids  = _pad_left(sequence[:-3], max_seq_len)
               timestamps = _pad_left(ts[:-3], max_seq_len)
               target_ids = _pad_left(sequence[1:-2], max_seq_len)
               (every non-zero position predicts the next item in one forward pass)

    Args:
        df: Filtered DataFrame with columns [user_id, parent_asin, timestamp].
        max_seq_len: Length of input_ids in each TFRecord example.
        output_dir: Directory to write all output files.
    """
    import numpy as np
    import tensorflow as tf  # lazy import — keeps module importable without TF on PATH

    def _make_eval_example(
        input_ids: list[int],
        timestamps: list[int],
        ratings: list[int],
        target_id: int,
        target_timestamp: int,
    ) -> tf.train.Example:
        return tf.train.Example(features=tf.train.Features(feature={
            "input_ids":        tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids)),
            "timestamps":       tf.train.Feature(int64_list=tf.train.Int64List(value=timestamps)),
            "ratings":          tf.train.Feature(int64_list=tf.train.Int64List(value=ratings)),
            "target_id":        tf.train.Feature(int64_list=tf.train.Int64List(value=[target_id])),
            "target_timestamp": tf.train.Feature(int64_list=tf.train.Int64List(value=[target_timestamp])),
        }))

    def _make_train_example(
        input_ids: list[int],
        timestamps: list[int],
        ratings: list[int],
        target_ids: list[int],
        target_timestamps: list[int],
    ) -> tf.train.Example:
        return tf.train.Example(features=tf.train.Features(feature={
            "input_ids":         tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids)),
            "timestamps":        tf.train.Feature(int64_list=tf.train.Int64List(value=timestamps)),
            "ratings":           tf.train.Feature(int64_list=tf.train.Int64List(value=ratings)),
            "target_ids":        tf.train.Feature(int64_list=tf.train.Int64List(value=target_ids)),
            "target_timestamps": tf.train.Feature(int64_list=tf.train.Int64List(value=target_timestamps)),
        }))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Assign item IDs: 0 = padding, real items start at 1 (sorted for determinism)
    unique_asins = sorted(df["parent_asin"].unique())
    item_map = {asin: idx + 1 for idx, asin in enumerate(unique_asins)}
    vocab_size = len(item_map)

    pd.DataFrame(
        {"parent_asin": list(item_map.keys()), "item_id": list(item_map.values())}
    ).to_parquet(out / "item_map.parquet", index=False)
    (out / "vocab_size.txt").write_text(str(vocab_size))

    train_counts = np.zeros(vocab_size + 1, dtype=np.float64)
    n_train_examples = 0

    train_writer = tf.io.TFRecordWriter(str(out / "train.tfrecord"))
    val_writer = tf.io.TFRecordWriter(str(out / "val.tfrecord"))
    test_writer = tf.io.TFRecordWriter(str(out / "test.tfrecord"))

    try:
        has_ratings = "rating" in df.columns
        for _user_id, user_df in df.groupby("user_id"):
            sorted_df = user_df.sort_values("timestamp")
            seq = [item_map[asin] for asin in sorted_df["parent_asin"]]
            ts  = sorted_df["timestamp"].tolist()
            rat = sorted_df["rating"].tolist() if has_ratings else [0] * len(seq)

            if len(seq) < 3:
                continue
            test_writer.write(
                _make_eval_example(
                    _pad_left(seq[:-1], max_seq_len),
                    _pad_left(ts[:-1],  max_seq_len),
                    _pad_left(rat[:-1], max_seq_len),
                    seq[-1],
                    ts[-1],
                ).SerializeToString()
            )
            val_writer.write(
                _make_eval_example(
                    _pad_left(seq[:-2], max_seq_len),
                    _pad_left(ts[:-2],  max_seq_len),
                    _pad_left(rat[:-2], max_seq_len),
                    seq[-2],
                    ts[-2],
                ).SerializeToString()
            )
            # Autoregressive training sequence: seq[:-2] has len >= 3 under 5-core
            train_seq = seq[:-2]
            train_ts  = ts[:-2]
            train_rat = rat[:-2]
            if len(train_seq) >= 2:
                for item_id in train_seq[1:][-max_seq_len:]:
                    train_counts[item_id] += 1.0
                train_writer.write(
                    _make_train_example(
                        _pad_left(train_seq[:-1], max_seq_len),
                        _pad_left(train_ts[:-1],  max_seq_len),
                        _pad_left(train_rat[:-1], max_seq_len),
                        _pad_left(train_seq[1:],  max_seq_len),
                        _pad_left(train_ts[1:],   max_seq_len),
                    ).SerializeToString()
                )
                n_train_examples += 1
    finally:
        train_writer.close()
        val_writer.close()
        test_writer.close()

    # Smoothed unigram item probabilities from training targets only (for log-Q correction).
    # Index 0 (padding) stays 0.0; real items 1..vocab_size sum to 1.0.
    smoothed = train_counts[1:] + 1.0
    item_probs = np.zeros(vocab_size + 1, dtype=np.float32)
    item_probs[1:] = (smoothed / smoothed.sum()).astype(np.float32)
    np.save(out / "item_probs.npy", item_probs)
    print(
        f"Wrote {n_train_examples:,} training examples "
        f"covering {int(train_counts.sum()):,} target interactions"
    )


def write_tfrecords_from_arrays(
    u_np,
    g_np,
    t_np,
    r_np,
    gid_list: list[str],
    max_seq_len: int,
    output_dir: str | Path,
    num_train_shards: int = 1,
    compression: str = "",
    train_windows: int = 1,
    history_profile_len: int = 0,
    fixed_item_map: dict[str, int] | None = None,
    shuffle_users: bool = True,
    shuffle_seed: int = 42,
) -> None:
    """Memory-efficient NumPy-native TFRecord writer (scales to all 51 US states).

    ``train_windows > 1`` additionally writes older, non-overlapping windows of long
    histories as extra training examples (see :func:`window_bounds`), so interactions
    beyond the most recent ``max_seq_len`` are still used as training targets.

    ``history_profile_len > 0`` adds an ``old_ids`` feature to every example: the most
    recent ``history_profile_len`` visits strictly *before* that example's input window
    (left-padded with 0), for long-term history profiles.

    Sorts compact ``int32``/``int64`` arrays directly via ``np.lexsort`` and writes
    sharded ``train-*.tfrecord`` (or single ``train.tfrecord`` when ``num_train_shards == 1``)
    without ever materialising a Pandas DataFrame of string IDs.
    """
    import numpy as np
    import tensorflow as tf  # lazy import

    def _make_eval_example(input_ids, timestamps, ratings, target_id, target_timestamp, old_ids=None):
        feats = {
            "input_ids":        tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids)),
            "timestamps":       tf.train.Feature(int64_list=tf.train.Int64List(value=timestamps)),
            "ratings":          tf.train.Feature(int64_list=tf.train.Int64List(value=ratings)),
            "target_id":        tf.train.Feature(int64_list=tf.train.Int64List(value=[target_id])),
            "target_timestamp": tf.train.Feature(int64_list=tf.train.Int64List(value=[target_timestamp])),
        }
        if old_ids is not None:
            feats["old_ids"] = tf.train.Feature(int64_list=tf.train.Int64List(value=old_ids))
        return tf.train.Example(features=tf.train.Features(feature=feats))

    def _make_train_example(input_ids, timestamps, ratings, target_ids, target_timestamps, old_ids=None):
        feats = {
            "input_ids":         tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids)),
            "timestamps":        tf.train.Feature(int64_list=tf.train.Int64List(value=timestamps)),
            "ratings":           tf.train.Feature(int64_list=tf.train.Int64List(value=ratings)),
            "target_ids":        tf.train.Feature(int64_list=tf.train.Int64List(value=target_ids)),
            "target_timestamps": tf.train.Feature(int64_list=tf.train.Int64List(value=target_timestamps)),
        }
        if old_ids is not None:
            feats["old_ids"] = tf.train.Feature(int64_list=tf.train.Int64List(value=old_ids))
        return tf.train.Example(features=tf.train.Features(feature=feats))

    K = int(history_profile_len)

    def _old(before: list[int]):
        """Most recent K visits strictly before an input window (None when disabled)."""
        return _pad_left(before, K) if K > 0 else None

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Remap surviving raw item codes to deterministic sorted 1..vocab_size IDs
    # (or reuse a caller-supplied parent_asin -> item_id table so cached metadata stays aligned).
    surviving_codes = np.unique(g_np)
    if fixed_item_map is not None:
        missing = [gid_list[int(c)] for c in surviving_codes if gid_list[int(c)] not in fixed_item_map]
        if missing:
            raise RuntimeError(
                f"{len(missing)} surviving items missing from fixed_item_map (e.g. {missing[:3]})"
            )
        asin_to_new_id = fixed_item_map
        vocab_size = max(fixed_item_map.values())
        ordered = sorted(fixed_item_map.items(), key=lambda kv: kv[1])
        item_map_df = pd.DataFrame(
            {"parent_asin": [a for a, _ in ordered], "item_id": np.array([i for _, i in ordered], dtype=np.int32)}
        )
    else:
        surviving_asins = sorted(gid_list[int(c)] for c in surviving_codes)
        asin_to_new_id = {asin: idx + 1 for idx, asin in enumerate(surviving_asins)}
        vocab_size = len(surviving_asins)
        item_map_df = pd.DataFrame(
            {"parent_asin": surviving_asins, "item_id": np.arange(1, vocab_size + 1, dtype=np.int32)}
        )

    code_remap = np.zeros(len(gid_list), dtype=np.int32)
    for c in surviving_codes:
        code_remap[int(c)] = asin_to_new_id[gid_list[int(c)]]
    item_ids_all = code_remap[g_np]

    item_map_df.to_parquet(out / "item_map.parquet", index=False)
    (out / "vocab_size.txt").write_text(str(vocab_size))

    # Sort by (user_code, timestamp) purely in NumPy
    order = np.lexsort((t_np, u_np))
    u_s = u_np[order]
    i_s = item_ids_all[order]
    t_s = t_np[order]
    r_s = r_np[order]
    del order, item_ids_all

    boundaries = np.flatnonzero(np.diff(u_s)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(u_s)]))
    if shuffle_users and len(starts) > 1:
        # Shuffle users across all shards and val/test splits so multi-state datasets
        # (ingested state-by-state AL->WY) mix all states uniformly in every batch and eval slice.
        perm = np.random.default_rng(shuffle_seed).permutation(len(starts))
        starts = starts[perm]
        ends = ends[perm]

    writer_opts = tf.io.TFRecordOptions(compression_type=compression) if compression else None
    train_counts = np.zeros(vocab_size + 1, dtype=np.float64)
    n_train_examples = 0
    if num_train_shards <= 1:
        train_writers = [tf.io.TFRecordWriter(str(out / "train.tfrecord"), options=writer_opts)]
    else:
        train_writers = [
            tf.io.TFRecordWriter(str(out / f"train-{s:03d}.tfrecord"), options=writer_opts)
            for s in range(num_train_shards)
        ]
    val_writer = tf.io.TFRecordWriter(str(out / "val.tfrecord"), options=writer_opts)
    test_writer = tf.io.TFRecordWriter(str(out / "test.tfrecord"), options=writer_opts)

    try:
        for user_idx, (st, en) in enumerate(zip(starts, ends)):
            if en - st < 3:
                continue
            seq = i_s[st:en].tolist()
            ts = t_s[st:en].tolist()
            rat = r_s[st:en].tolist()

            test_in = seq[:-1]
            test_writer.write(
                _make_eval_example(
                    _pad_left(test_in, max_seq_len),
                    _pad_left(ts[:-1], max_seq_len),
                    _pad_left(rat[:-1], max_seq_len),
                    seq[-1],
                    ts[-1],
                    _old(test_in[: max(0, len(test_in) - max_seq_len)]),
                ).SerializeToString()
            )
            val_in = seq[:-2]
            val_writer.write(
                _make_eval_example(
                    _pad_left(val_in, max_seq_len),
                    _pad_left(ts[:-2], max_seq_len),
                    _pad_left(rat[:-2], max_seq_len),
                    seq[-2],
                    ts[-2],
                    _old(val_in[: max(0, len(val_in) - max_seq_len)]),
                ).SerializeToString()
            )
            train_seq = seq[:-2]
            train_ts = ts[:-2]
            train_rat = rat[:-2]
            for w_idx, (ws, we) in enumerate(window_bounds(len(train_seq), max_seq_len, train_windows)):
                w_seq, w_ts, w_rat = train_seq[ws:we], train_ts[ws:we], train_rat[ws:we]
                for iid in w_seq[1:]:
                    train_counts[iid] += 1.0
                train_writers[(user_idx + w_idx) % len(train_writers)].write(
                    _make_train_example(
                        _pad_left(w_seq[:-1], max_seq_len),
                        _pad_left(w_ts[:-1], max_seq_len),
                        _pad_left(w_rat[:-1], max_seq_len),
                        _pad_left(w_seq[1:], max_seq_len),
                        _pad_left(w_ts[1:], max_seq_len),
                        _old(train_seq[:ws]),
                    ).SerializeToString()
                )
                n_train_examples += 1
    finally:
        for w in train_writers:
            w.close()
        val_writer.close()
        test_writer.close()

    smoothed = train_counts[1:] + 1.0
    item_probs = np.zeros(vocab_size + 1, dtype=np.float32)
    item_probs[1:] = (smoothed / smoothed.sum()).astype(np.float32)
    np.save(out / "item_probs.npy", item_probs)
    print(
        f"Wrote {n_train_examples:,} training examples "
        f"covering {int(train_counts.sum()):,} target interactions"
    )
