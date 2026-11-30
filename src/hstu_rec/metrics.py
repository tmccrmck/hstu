from __future__ import annotations

# keras is imported at the top level here — this module is always loaded inside
# backend-enabled function bodies (build_model / evaluate), never at package
# import time, so these imports are effectively lazy.
import keras


class NDCGAtK(keras.metrics.Metric):
    """Normalised Discounted Cumulative Gain @ K as a backend-agnostic Keras metric.

    Expects:
        y_true: int32 tensor of shape (batch,) — ground-truth item IDs
        y_pred: float32 tensor of shape (batch, vocab_size+1) — logits
    """

    def __init__(self, k: int = 10, name: str | None = None, **kwargs):
        super().__init__(name=name or f"ndcg_at_{k}", **kwargs)
        self.k = k
        self._total = self.add_weight(name="total", initializer="zeros")
        self._count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = keras.ops.cast(y_true, "int32")
        y_pred = keras.ops.convert_to_tensor(y_pred)
        k = min(self.k, int(y_pred.shape[-1]))
        # top-k indices per example: (batch, k)
        _, top_k_ids = keras.ops.top_k(y_pred, k=k)
        top_k_ids = keras.ops.cast(top_k_ids, "int32")

        # position of true item in top-k
        y_true_exp = keras.ops.expand_dims(y_true, axis=1)      # (batch, 1)
        matches = keras.ops.equal(top_k_ids, y_true_exp)         # (batch, k)
        found = keras.ops.any(matches, axis=1)                   # (batch,)

        # rank (0-indexed) of the first match
        ranks = keras.ops.argmax(keras.ops.cast(matches, "int32"), axis=1)  # (batch,)

        # NDCG contribution: log2(2) / log2(rank+2) = log(2) / log(rank+2)
        ranks_f = keras.ops.cast(ranks, "float32")
        gain = keras.ops.log(2.0) / keras.ops.log(ranks_f + 2.0)
        gain = keras.ops.where(found, gain, keras.ops.zeros_like(gain))

        if sample_weight is not None:
            w = keras.ops.cast(sample_weight, "float32")
            gain = gain * w
            count_add = keras.ops.sum(w)
        else:
            count_add = keras.ops.cast(keras.ops.shape(y_true)[0], "float32")

        self._total.assign_add(keras.ops.sum(gain))
        self._count.assign_add(count_add)

    def result(self):
        return keras.ops.divide_no_nan(self._total, self._count)

    def reset_state(self):
        self._total.assign(0.0)
        self._count.assign(0.0)

    def get_config(self):
        return {"k": self.k, "name": self.name}


class HRAtK(keras.metrics.Metric):
    """Hit Rate @ K as a backend-agnostic Keras metric.

    A hit is when the true item appears anywhere in the top-K predictions.

    Expects:
        y_true: int32 tensor of shape (batch,) — ground-truth item IDs
        y_pred: float32 tensor of shape (batch, vocab_size+1) — logits
    """

    def __init__(self, k: int = 10, name: str | None = None, **kwargs):
        super().__init__(name=name or f"hr_at_{k}", **kwargs)
        self.k = k
        self._total = self.add_weight(name="total", initializer="zeros")
        self._count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = keras.ops.cast(y_true, "int32")
        y_pred = keras.ops.convert_to_tensor(y_pred)
        k = min(self.k, int(y_pred.shape[-1]))
        _, top_k_ids = keras.ops.top_k(y_pred, k=k)
        top_k_ids = keras.ops.cast(top_k_ids, "int32")

        y_true_exp = keras.ops.expand_dims(y_true, axis=1)                # (batch, 1)
        hits = keras.ops.any(keras.ops.equal(top_k_ids, y_true_exp), axis=1)  # (batch,)
        hits_f = keras.ops.cast(hits, "float32")

        if sample_weight is not None:
            w = keras.ops.cast(sample_weight, "float32")
            hits_f = hits_f * w
            count_add = keras.ops.sum(w)
        else:
            count_add = keras.ops.cast(keras.ops.shape(y_true)[0], "float32")

        self._total.assign_add(keras.ops.sum(hits_f))
        self._count.assign_add(count_add)

    def result(self):
        return keras.ops.divide_no_nan(self._total, self._count)

    def reset_state(self):
        self._total.assign(0.0)
        self._count.assign(0.0)

    def get_config(self):
        return {"k": self.k, "name": self.name}
