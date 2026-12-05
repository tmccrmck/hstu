"""TFRecord writer tests.

Tests marked @pytest.mark.slow call write_tfrecords (which imports TensorFlow)
and are skipped locally by default. Run on the GPU machine with:
    uv run pytest -m slow
"""
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def five_users_df():
    """5 users × 7 items each. All pass 5-core. Items shared across users."""
    rows = []
    for u in range(5):
        for i in range(7):
            rows.append({"user_id": f"u{u}", "parent_asin": f"ASIN{i}", "timestamp": i * 1000})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fast tests — pure Python, no TF import
# ---------------------------------------------------------------------------

def test_pad_left_short_sequence():
    from hstu_rec.preprocess.tfrecords import _pad_left
    assert _pad_left([1, 2, 3], 5) == [0, 0, 1, 2, 3]


def test_pad_left_exact_length():
    from hstu_rec.preprocess.tfrecords import _pad_left
    assert _pad_left([1, 2, 3], 3) == [1, 2, 3]


def test_pad_left_truncates_from_left():
    from hstu_rec.preprocess.tfrecords import _pad_left
    assert _pad_left([1, 2, 3, 4, 5], 3) == [3, 4, 5]


# ---------------------------------------------------------------------------
# Slow tests — call write_tfrecords which imports TensorFlow
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_write_tfrecords_creates_expected_files(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    assert (tmp_path / "train.tfrecord").exists()
    assert (tmp_path / "val.tfrecord").exists()
    assert (tmp_path / "test.tfrecord").exists()
    assert (tmp_path / "item_map.parquet").exists()
    assert (tmp_path / "vocab_size.txt").exists()


@pytest.mark.slow
def test_write_tfrecords_vocab_size(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    assert int((tmp_path / "vocab_size.txt").read_text().strip()) == 7


@pytest.mark.slow
def test_write_tfrecords_item_map(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    item_df = pd.read_parquet(tmp_path / "item_map.parquet")
    item_map = dict(zip(item_df["parent_asin"], item_df["item_id"]))
    assert set(item_map.keys()) == {f"ASIN{i}" for i in range(7)}
    assert min(item_map.values()) == 1
    assert max(item_map.values()) == 7
    assert len(set(item_map.values())) == 7


@pytest.mark.slow
def test_val_has_one_example_per_user(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    import tensorflow as tf
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    ds = tf.data.TFRecordDataset(str(tmp_path / "val.tfrecord"))
    assert sum(1 for _ in ds) == 5


@pytest.mark.slow
def test_test_has_one_example_per_user(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    import tensorflow as tf
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    ds = tf.data.TFRecordDataset(str(tmp_path / "test.tfrecord"))
    assert sum(1 for _ in ds) == 5


@pytest.mark.slow
def test_train_example_count(five_users_df, tmp_path):
    # All-position causal training: 1 sequence example per user
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    import tensorflow as tf
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    ds = tf.data.TFRecordDataset(str(tmp_path / "train.tfrecord"))
    assert sum(1 for _ in ds) == 5


@pytest.mark.slow
def test_write_tfrecords_timestamps_written(five_users_df, tmp_path):
    """timestamps field is written and has the same length as input_ids."""
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    import tensorflow as tf
    write_tfrecords(five_users_df, max_seq_len=5, output_dir=str(tmp_path))
    features = {
        "input_ids":  tf.io.FixedLenFeature([5], tf.int64),
        "timestamps": tf.io.FixedLenFeature([5], tf.int64),
        "target_id":  tf.io.FixedLenFeature([1], tf.int64),
    }
    ds = tf.data.TFRecordDataset(str(tmp_path / "val.tfrecord"))
    for raw in ds:
        parsed = tf.io.parse_single_example(raw, features)
        assert parsed["timestamps"].shape == (5,)
        assert parsed["timestamps"].dtype == tf.int64
        # padding positions (where input_ids==0) must have timestamp 0
        ids = parsed["input_ids"].numpy()
        ts  = parsed["timestamps"].numpy()
        for i, (iid, t) in enumerate(zip(ids, ts)):
            if iid == 0:
                assert t == 0, f"padding position {i} has non-zero timestamp {t}"


@pytest.mark.slow
def test_input_ids_left_padded_and_targets_real(five_users_df, tmp_path):
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    import tensorflow as tf
    write_tfrecords(five_users_df, max_seq_len=50, output_dir=str(tmp_path))
    features = {
        "input_ids": tf.io.FixedLenFeature([50], tf.int64),
        "target_ids": tf.io.FixedLenFeature([50], tf.int64),
    }
    train_ds = tf.data.TFRecordDataset(str(tmp_path / "train.tfrecord"))
    count = 0
    for raw in train_ds:
        parsed = tf.io.parse_single_example(raw, features)
        ids = parsed["input_ids"].numpy().tolist()
        targets = parsed["target_ids"].numpy().tolist()
        # L=7 → train_seq = seq[:-2] has len 5 → 4 input/target pairs, 46 left pads
        assert ids.count(0) == 46
        assert targets.count(0) == 46
        for iid, tid in zip(ids, targets):
            if iid == 0:
                assert tid == 0
            else:
                assert tid >= 1  # real next-item target
        count += 1
    assert count == 5


def test_window_bounds_single_window_matches_legacy():
    from hstu_rec.preprocess.tfrecords import window_bounds
    # Legacy: inputs train_seq[:-1][-L:], targets train_seq[1:][-L:] -> last L+1 items
    assert window_bounds(120, 50, 1) == [(69, 120)]
    assert window_bounds(10, 50, 1) == [(0, 10)]
    assert window_bounds(1, 50, 1) == []


def test_window_bounds_cover_every_target_once():
    from hstu_rec.preprocess.tfrecords import window_bounds
    n, L = 237, 50
    bounds = window_bounds(n, L, 100)
    targets = [t for s, e in bounds for t in range(s + 1, e)]
    assert sorted(targets) == list(range(1, n))  # every position except the first, exactly once
    assert all(e - s <= L + 1 for s, e in bounds)
    assert bounds[0] == (n - L - 1, n)


def test_window_bounds_respects_cap():
    from hstu_rec.preprocess.tfrecords import window_bounds
    assert len(window_bounds(1000, 50, 8)) == 8
    assert len(window_bounds(60, 50, 8)) == 2
