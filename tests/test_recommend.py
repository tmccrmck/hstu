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
