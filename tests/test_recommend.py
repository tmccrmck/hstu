"""Fast tests for recommend_ids() using a lightweight dummy model (no TF/JAX)."""
import numpy as np

from hstu_rec.recommend import recommend_ids


class _DummyModel:
    def __init__(self, logits: np.ndarray):
        self._logits = logits

    def __call__(self, inputs, training=False):
        assert training is False
        return self._logits


def test_recommend_ids_ranks_and_excludes_padding_and_seen():
    # vocab_size = 5 → logits shape (1, 6); index 0 is padding with huge score
    logits = np.array([[999.0, 1.0, 5.0, 3.0, 4.0, 2.0]], dtype=np.float32)
    model = _DummyModel(logits)

    recs = recommend_ids(model, history_ids=[2], max_sequence_length=4, top_k=3, exclude_seen=True)
    ids = [i for i, _ in recs]
    scores = [s for _, s in recs]

    # Padding (0) and seen item (2) must be excluded → top 3 are [4, 3, 5]
    assert ids == [4, 3, 5]
    assert scores == sorted(scores, reverse=True)


def test_recommend_ids_can_include_seen():
    logits = np.array([[999.0, 1.0, 5.0, 3.0, 4.0, 2.0]], dtype=np.float32)
    model = _DummyModel(logits)

    recs = recommend_ids(model, history_ids=[2], max_sequence_length=4, top_k=2, exclude_seen=False)
    assert [i for i, _ in recs] == [2, 4]


def test_build_inputs_splits_old_ids_and_wires_target_time():
    from hstu_rec.recommend import build_inputs

    hist = [11, 12, 13, 14, 15, 16]
    ts = [100, 200, 300, 400, 500, 600]
    x = build_inputs(
        hist, max_sequence_length=4, timestamps=ts, use_timestamps=True,
        ratings=[1, 2, 3, 4, 5, 4], use_ratings=True,
        target_timestamp=999, use_target_time=True, history_profile_len=3,
    )
    assert x["input_ids"].tolist() == [[13, 14, 15, 16]]
    assert x["timestamps"].tolist() == [[300, 400, 500, 600]]
    assert x["ratings"].tolist() == [[3, 4, 5, 4]]
    assert x["old_ids"].tolist() == [[0, 11, 12]]
    assert x["target_timestamps"].tolist() == [999]


def test_build_inputs_default_timestamps_are_realistic_and_ratings_unknown():
    from hstu_rec.recommend import build_inputs

    x = build_inputs([1, 2, 3], max_sequence_length=4, use_timestamps=True,
                     use_ratings=True, target_timestamp=10 * 86_400, use_target_time=True)
    ts = x["timestamps"][0].tolist()
    assert ts == [0, 7 * 86_400, 8 * 86_400, 9 * 86_400]  # one per day, ending before target
    assert x["ratings"][0].tolist() == [0, 0, 0, 0]
    assert "old_ids" not in x
