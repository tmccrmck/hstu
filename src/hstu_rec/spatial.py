"""Float32 3D unit-sphere spatial attention and candidate distance bias layers."""
from __future__ import annotations

import keras
import numpy as np

from hstu_rec.static_tables import (
    _TrainableOnlySerializationMixin,
    add_static_table,
    to_replicated_tensor,
)


def _unit_sphere_xyz(latitudes, longitudes) -> np.ndarray:
    """Convert ``(lat, lon)`` degrees to ``(V, 3)`` float32 unit-sphere coordinates."""
    lats = np.asarray(latitudes, dtype=np.float64) * (np.pi / 180.0)
    lons = np.asarray(longitudes, dtype=np.float64) * (np.pi / 180.0)
    cos_lat = np.cos(lats)
    return np.stack([cos_lat * np.cos(lons), cos_lat * np.sin(lons), np.sin(lats)], axis=-1).astype(np.float32)


def _chord_dist_km(p1, p2):
    """Fast 3D unit-sphere chord distance (km); matches great-circle to <0.4% up to 2,000 km."""
    diff = p1 - p2
    return 6371.0 * keras.ops.sqrt(keras.ops.maximum(keras.ops.sum(keras.ops.square(diff), axis=-1), 0.0))


def _causal_cummin(x):
    """Hillis-Steele parallel prefix minimum along axis=1 in ceil(log2(L)) steps."""
    seq_len = x.shape[1]
    out = x
    step = 1
    while step < seq_len:
        pad_width = [(0, 0), (step, 0)] + [(0, 0)] * (len(x.shape) - 2)
        shifted = keras.ops.pad(out[:, :-step], pad_width, constant_values=1e9)
        out = keras.ops.minimum(out, shifted)
        step *= 2
    return out


class RelativeSpatialDistanceBias(_TrainableOnlySerializationMixin, keras.layers.Layer):
    """Per-head log-bucketed pairwise distance attention bias ``(B, H, L, L)`` (or ``(B, L, L)``)."""

    def __init__(self, latitudes, longitudes, num_buckets: int = 32, num_heads: int = 1, **kwargs):
        # Pin float32 so Keras mixed_precision never autocasts unit-sphere coords to fp16/bf16
        # (bf16 has ~50 km ULP on Earth's radius, collapsing nearby POIs to 0 km).
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        self._num_heads = num_heads
        lats = np.asarray(latitudes, dtype=np.float32)
        lons = np.asarray(longitudes, dtype=np.float32)
        self._pts = add_static_table(self, "spatial_pts", _unit_sphere_xyz(lats, lons), dtype="float32")
        self._valid = add_static_table(self, "spatial_valid", (lats != 0.0) | (lons != 0.0), dtype="bool")

    def build(self, input_shape):
        shape = (self._num_heads, self._num_buckets + 1) if self._num_heads > 1 else (self._num_buckets + 1,)
        self._dist_w = self.add_weight(
            shape=shape,
            initializer=keras.initializers.RandomNormal(mean=0.0, stddev=0.02),
            trainable=True,
            name="dist_w",
        )

    def call(self, input_ids):
        pts = keras.ops.take(self._pts, input_ids, axis=0)  # (B, L, 3)
        valid = keras.ops.take(self._valid, input_ids, axis=0)
        dist_km = _chord_dist_km(keras.ops.expand_dims(pts, 2), keras.ops.expand_dims(pts, 1))

        buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
        buckets = keras.ops.cast(keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32")
        pair_valid = keras.ops.logical_and(
            keras.ops.expand_dims(valid, 2), keras.ops.expand_dims(valid, 1)
        )
        buckets = keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))
        if self._num_heads > 1:
            # take(..., axis=-1) -> (H, B, L, L), transpose -> (B, H, L, L)
            return keras.ops.transpose(keras.ops.take(self._dist_w, buckets, axis=-1), (1, 0, 2, 3))
        return keras.ops.take(self._dist_w, buckets, axis=0)


class CandidateDistanceBias(_TrainableOnlySerializationMixin, keras.layers.Layer):
    """User-conditioned multi-modal distance logit bias (last-place + centroid + min-to-history)."""

    def __init__(self, latitudes, longitudes, num_buckets: int = 32, model_dim: int | None = None, **kwargs):
        # Pin float32 so unit-sphere distances and 1e9 masks never quantize or overflow in fp16/bf16.
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        lats = np.asarray(latitudes, dtype=np.float32)
        lons = np.asarray(longitudes, dtype=np.float32)
        self._pts = add_static_table(self, "cand_pts", _unit_sphere_xyz(lats, lons), dtype="float32")
        self._valid = add_static_table(self, "cand_valid", (lats != 0.0) | (lons != 0.0), dtype="bool")
        self._dist_w = self.add_weight(
            shape=(self._num_buckets + 1,),
            initializer="zeros",
            trainable=True,
            name="cand_dist_w",
        )
        self._centroid_dist_w = self.add_weight(
            shape=(self._num_buckets + 1,),
            initializer="zeros",
            trainable=True,
            name="centroid_dist_w",
        )
        self._min_dist_w = self.add_weight(
            shape=(self._num_buckets + 1,),
            initializer="zeros",
            trainable=True,
            name="min_dist_w",
        )
        if model_dim is not None:
            def _make_user_proj(name: str):
                layer = keras.layers.Dense(
                    self._num_buckets + 1,
                    use_bias=False,
                    kernel_initializer="zeros",
                    dtype="float32",
                    name=name,
                )
                layer.build((None, model_dim))
                return layer

            self._user_dist_proj = _make_user_proj("user_dist_proj")
            self._user_centroid_proj = _make_user_proj("user_centroid_proj")
            self._user_min_dist_proj = _make_user_proj("user_min_dist_proj")
            bucket_mask = np.ones((1, self._num_buckets + 1), dtype=np.float32)
            bucket_mask[0, 0] = 0.0
            self._valid_bucket_mask = to_replicated_tensor(bucket_mask, dtype="float32")
        else:
            self._user_dist_proj = None
            self._user_centroid_proj = None
            self._user_min_dist_proj = None
            self._valid_bucket_mask = None
        self.built = True

    def precompute_user_tables(self, user_emb):
        """Precompute ``(dist_table, centroid_table, min_dist_table)`` of shape ``(N, B+1)`` once per step."""
        if user_emb is None or self._user_dist_proj is None:
            return None, None, None
        u = keras.ops.cast(user_emb, "float32")
        dist_t = keras.ops.expand_dims(self._dist_w, axis=0) + self._user_dist_proj(u) * self._valid_bucket_mask
        cent_t = keras.ops.expand_dims(self._centroid_dist_w, axis=0) + self._user_centroid_proj(u) * self._valid_bucket_mask
        min_t = keras.ops.expand_dims(self._min_dist_w, axis=0) + self._user_min_dist_proj(u) * self._valid_bucket_mask
        return dist_t, cent_t, min_t

    def _lookup_bias(self, base_w, user_proj, buckets, user_emb=None, table=None):
        """Look up ``base_w[buckets]`` plus optional user-conditioned residual."""
        if table is None and (user_emb is None or user_proj is None):
            return keras.ops.take(base_w, buckets, axis=0)
        if table is None:
            u = keras.ops.cast(user_emb, "float32")
            table = keras.ops.expand_dims(base_w, axis=0) + user_proj(u) * self._valid_bucket_mask
        if len(buckets.shape) == 1:
            return keras.ops.squeeze(
                keras.ops.take_along_axis(table, keras.ops.expand_dims(buckets, axis=1), axis=1),
                axis=1,
            )
        return keras.ops.take_along_axis(table, buckets, axis=1)

    def prefix_centroids(self, input_ids):
        """Causal spherical prefix centroid ``(cpts (B, L, 3), cvalid (B, L))``."""
        pts = keras.ops.take(self._pts, input_ids, axis=0)  # (B, L, 3)
        v = keras.ops.take(self._valid, input_ids, axis=0)
        vf = keras.ops.expand_dims(keras.ops.cast(v, "float32"), axis=-1)
        cnt = keras.ops.cumsum(vf, axis=1)
        raw = keras.ops.cumsum(pts * vf, axis=1)
        norm = keras.ops.sqrt(keras.ops.maximum(keras.ops.sum(keras.ops.square(raw), axis=-1, keepdims=True), 1e-12))
        cpts = raw / norm
        cv = keras.ops.greater(keras.ops.squeeze(cnt, axis=-1), 0.0)
        return cpts, cv

    def _buckets_from_dist(self, dist_km, pair_valid):
        buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
        buckets = keras.ops.cast(keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32")
        return keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))

    def _buckets_from_pts(self, p1, v1, p2, v2):
        return self._buckets_from_dist(_chord_dist_km(p1, p2), keras.ops.logical_and(v1, v2))

    def score_pairs(
        self, anchor_ids, target_ids, cpts=None, cv=None, user_emb=None, user_tables=None, seq_ids=None
    ):
        dist_t, cent_t, min_t = user_tables if user_tables is not None else (None, None, None)
        p1 = keras.ops.take(self._pts, anchor_ids, axis=0)
        v1 = keras.ops.take(self._valid, anchor_ids, axis=0)
        p2 = keras.ops.take(self._pts, target_ids, axis=0)
        v2 = keras.ops.take(self._valid, target_ids, axis=0)
        b = self._buckets_from_pts(p1, v1, p2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb, table=dist_t)
        if cpts is not None:
            cb = self._buckets_from_pts(cpts, cv, p2, v2)
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb, table=cent_t
            )
        if seq_ids is not None:
            # Causal min distance from target_ids[b, i] to any valid history item seq_ids[b, t <= i]
            seq_len = seq_ids.shape[1]
            h_pts = keras.ops.take(self._pts, seq_ids, axis=0)    # (B, L, 3)
            h_v = keras.ops.take(self._valid, seq_ids, axis=0)    # (B, L)
            t_pts = keras.ops.reshape(p2, (-1, seq_len, 3))       # (B, L, 3)
            d_all = _chord_dist_km(keras.ops.expand_dims(t_pts, 2), keras.ops.expand_dims(h_pts, 1))  # (B, L, L)
            causal = keras.ops.tril(keras.ops.ones((seq_len, seq_len), dtype="bool"))
            valid_ht = keras.ops.logical_and(keras.ops.expand_dims(h_v, 1), keras.ops.expand_dims(causal, 0))
            d_masked = keras.ops.where(valid_ht, d_all, keras.ops.full_like(d_all, 1e9))
            min_d = keras.ops.reshape(keras.ops.min(d_masked, axis=2), (-1,))
            min_v = keras.ops.logical_and(keras.ops.reshape(keras.ops.any(valid_ht, axis=2), (-1,)), v2)
            mb = self._buckets_from_dist(min_d, min_v)
            bias = bias + self._lookup_bias(
                self._min_dist_w, self._user_min_dist_proj, mb, user_emb=user_emb, table=min_t
            )
        return keras.ops.expand_dims(bias, axis=-1)

    def score_matrix(
        self, anchor_ids, cand_ids, cpts=None, cv=None, user_emb=None, user_tables=None, seq_ids=None
    ):
        dist_t, cent_t, min_t = user_tables if user_tables is not None else (None, None, None)
        p1 = keras.ops.expand_dims(keras.ops.take(self._pts, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        p2 = keras.ops.expand_dims(keras.ops.take(self._pts, cand_ids, axis=0), 0)
        v2 = keras.ops.expand_dims(keras.ops.take(self._valid, cand_ids, axis=0), 0)
        b = self._buckets_from_pts(p1, v1, p2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb, table=dist_t)
        if cpts is not None:
            cb = self._buckets_from_pts(
                keras.ops.expand_dims(cpts, 1), keras.ops.expand_dims(cv, 1), p2, v2
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb, table=cent_t
            )
        if seq_ids is not None:
            # O(B * L * M) causal min via 6-step Hillis-Steele prefix scan
            h_pts = keras.ops.take(self._pts, seq_ids, axis=0)    # (B, L, 3)
            h_v = keras.ops.take(self._valid, seq_ids, axis=0)    # (B, L)
            c_pts = keras.ops.take(self._pts, cand_ids, axis=0)   # (M, 3)
            d_blm = _chord_dist_km(
                keras.ops.expand_dims(h_pts, 2), keras.ops.reshape(c_pts, (1, 1, -1, 3))
            )  # (B, L, M)
            d_blm = keras.ops.where(keras.ops.expand_dims(h_v, 2), d_blm, keras.ops.full_like(d_blm, 1e9))
            min_d = keras.ops.reshape(_causal_cummin(d_blm), (-1, keras.ops.shape(cand_ids)[0]))
            min_v = keras.ops.logical_and(keras.ops.less(min_d, 1e8), v2)
            mb = self._buckets_from_dist(min_d, min_v)
            bias = bias + self._lookup_bias(
                self._min_dist_w, self._user_min_dist_proj, mb, user_emb=user_emb, table=min_t
            )
        return bias

    def score_per_pos(
        self, anchor_ids, cand_ids_2d, cpts=None, cv=None, user_emb=None, user_tables=None, seq_ids=None
    ):
        dist_t, cent_t, min_t = user_tables if user_tables is not None else (None, None, None)
        p1 = keras.ops.expand_dims(keras.ops.take(self._pts, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        p2 = keras.ops.take(self._pts, cand_ids_2d, axis=0)
        v2 = keras.ops.take(self._valid, cand_ids_2d, axis=0)
        b = self._buckets_from_pts(p1, v1, p2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb, table=dist_t)
        if cpts is not None:
            cb = self._buckets_from_pts(
                keras.ops.expand_dims(cpts, 1), keras.ops.expand_dims(cv, 1), p2, v2
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb, table=cent_t
            )
        if seq_ids is not None:
            seq_len = seq_ids.shape[1]
            g = cand_ids_2d.shape[1]
            h_pts = keras.ops.take(self._pts, seq_ids, axis=0)    # (B, L, 3)
            h_v = keras.ops.take(self._valid, seq_ids, axis=0)    # (B, L)
            g_pts = keras.ops.reshape(p2, (-1, seq_len, g, 3))    # (B, L, G, 3)
            # (B, L, 1, G, 3) - (B, 1, L, 1, 3) -> (B, L, L, G)
            d_all = _chord_dist_km(
                keras.ops.expand_dims(g_pts, 2),
                keras.ops.expand_dims(keras.ops.expand_dims(h_pts, 1), 3),
            )
            causal = keras.ops.tril(keras.ops.ones((seq_len, seq_len), dtype="bool"))
            valid_ht = keras.ops.expand_dims(
                keras.ops.logical_and(keras.ops.expand_dims(h_v, 1), keras.ops.expand_dims(causal, 0)),
                axis=-1,
            )
            d_masked = keras.ops.where(valid_ht, d_all, keras.ops.full_like(d_all, 1e9))
            min_d = keras.ops.reshape(keras.ops.min(d_masked, axis=2), (-1, g))
            min_v = keras.ops.logical_and(keras.ops.less(min_d, 1e8), v2)
            mb = self._buckets_from_dist(min_d, min_v)
            bias = bias + self._lookup_bias(
                self._min_dist_w, self._user_min_dist_proj, mb, user_emb=user_emb, table=min_t
            )
        return bias

    def score_all(
        self, anchor_ids, cpts=None, cv=None, user_emb=None, user_tables=None, seq_ids=None
    ):
        if user_tables is None and user_emb is not None and self._user_dist_proj is not None:
            user_tables = self.precompute_user_tables(user_emb)
        dist_t, cent_t, min_t = user_tables if user_tables is not None else (None, None, None)
        p1 = keras.ops.expand_dims(keras.ops.take(self._pts, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        p2 = keras.ops.expand_dims(self._pts, 0)
        v2 = keras.ops.expand_dims(self._valid, 0)
        b = self._buckets_from_pts(p1, v1, p2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb, table=dist_t)
        if cpts is not None:
            cb = self._buckets_from_pts(
                keras.ops.expand_dims(cpts, 1), keras.ops.expand_dims(cv, 1), p2, v2
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb, table=cent_t
            )
        if seq_ids is not None:
            # O(B * V) memory via fori_loop over L history steps
            seq_len = keras.ops.shape(seq_ids)[1]
            h_pts = keras.ops.take(self._pts, seq_ids, axis=0)    # (B, L, 3)
            h_v = keras.ops.take(self._valid, seq_ids, axis=0)    # (B, L)
            init_min = keras.ops.full(
                (keras.ops.shape(anchor_ids)[0], keras.ops.shape(self._pts)[0]),
                1e9,
                dtype="float32",
            )

            def _step(t, cur_min):
                pt_t = keras.ops.expand_dims(h_pts[:, t, :], 1)   # (B, 1, 3)
                v_t = keras.ops.expand_dims(h_v[:, t], 1)         # (B, 1)
                d_t = _chord_dist_km(pt_t, p2)                    # (B, V)
                d_t = keras.ops.where(v_t, d_t, keras.ops.full_like(d_t, 1e9))
                return keras.ops.minimum(cur_min, d_t)

            min_d = keras.ops.fori_loop(0, seq_len, _step, init_min)
            min_v = keras.ops.logical_and(keras.ops.less(min_d, 1e8), v2)
            mb = self._buckets_from_dist(min_d, min_v)
            bias = bias + self._lookup_bias(
                self._min_dist_w, self._user_min_dist_proj, mb, user_emb=user_emb, table=min_t
            )
        return bias

    def call(self, inputs, user_emb=None):
        mask = keras.ops.not_equal(inputs, 0)
        seq_len = keras.ops.shape(inputs)[1]
        positions = keras.ops.arange(seq_len, dtype="int32")
        masked_pos = keras.ops.where(mask, positions, keras.ops.full_like(positions, -1))
        last_idx = keras.ops.argmax(masked_pos, axis=1)
        last_item_ids = keras.ops.squeeze(
            keras.ops.take_along_axis(inputs, keras.ops.expand_dims(last_idx, -1), axis=1),
            axis=1,
        )
        cpts_2d, cv_2d = self.prefix_centroids(inputs)
        return self.score_all(
            last_item_ids,
            cpts=cpts_2d[:, -1, :],
            cv=cv_2d[:, -1],
            user_emb=user_emb,
            seq_ids=inputs,
        )
