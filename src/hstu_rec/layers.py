"""Reusable Keras 3 layers for spatio-temporal HSTU POI recommendation."""
from __future__ import annotations

import keras
import numpy as np


def make_causal_mask(mask, dtype: str = "float32"):
    """Create a 3D causal self-attention mask ``(B, L, L)`` from a 2D padding mask ``(B, L)``."""
    attention_mask = keras.ops.multiply(
        keras.ops.expand_dims(mask, axis=-1),
        keras.ops.expand_dims(mask, axis=-2),
    )
    return keras.ops.tril(keras.ops.cast(attention_mask, dtype=dtype))


def default_time_bucketization(tensor, bucket_size: float = 0.301):
    """Log-bucketize timestamp deltas into discrete integer buckets."""
    clipped = keras.ops.clip(
        keras.ops.abs(keras.ops.cast(tensor, "float32")),
        x_min=1.0,
        x_max=1e9,
    )
    return keras.ops.cast(keras.ops.floor(keras.ops.log(clipped) / bucket_size), "int32")


def add_static_table(layer: keras.layers.Layer, name: str, arr, dtype: str):
    """Register a large frozen lookup table as a non-trainable ``keras.Variable``.

    Uses ``initializer="zeros"`` + ``assign()`` so Keras allocates the sharded
    device variable directly without capturing multi-GB arrays in MLIR/XLA or
    JIT-compiling a Python closure (which fails on Python 3.13 / older Keras).
    """
    if dtype == "bfloat16":
        try:
            import ml_dtypes
            arr_np = np.asarray(arr, dtype=ml_dtypes.bfloat16)
        except ImportError:
            arr_np = np.asarray(arr, dtype=np.float32)
    else:
        arr_np = np.asarray(arr, dtype=dtype)
    w = layer.add_weight(
        name=name,
        shape=arr_np.shape,
        dtype=dtype,
        initializer="zeros",
        trainable=False,
    )
    w.assign(keras.ops.convert_to_tensor(arr_np, dtype=dtype))
    return w


class _TrainableOnlySerializationMixin:
    """Save/load only trainable own variables; static tables are reloaded from disk."""

    def save_own_variables(self, store):
        for i, v in enumerate(self._trainable_variables):
            store[str(i)] = v.numpy()

    def load_own_variables(self, store):
        if len(store.keys()) != len(self._trainable_variables):
            raise ValueError(
                f"Layer '{self.name}' expected {len(self._trainable_variables)} trainable "
                f"variables, but checkpoint contains {len(store.keys())}."
            )
        for i, v in enumerate(self._trainable_variables):
            v.assign(store[str(i)])


def to_replicated_tensor(arr, dtype: str):
    """Convert array to tensor replicated across the active Keras DeviceMesh (if any)."""
    t = keras.ops.convert_to_tensor(arr, dtype=dtype)
    dist = keras.distribution.distribution()
    if dist is not None and hasattr(dist, "device_mesh") and dist.device_mesh is not None:
        layout = keras.distribution.TensorLayout(
            axes=(None,) * len(t.shape), device_mesh=dist.device_mesh
        )
        t = keras.distribution.distribute_tensor(t, layout)
    return t


class LastNonPaddingToken(keras.layers.Layer):
    """Extract the hidden state at the last non-padding position (padding ID = 0)."""

    def call(self, inputs, input_ids):
        mask = keras.ops.not_equal(input_ids, 0)
        seq_len = keras.ops.shape(input_ids)[1]
        positions = keras.ops.arange(seq_len, dtype="int32")
        masked_positions = keras.ops.where(
            mask, positions, keras.ops.full_like(positions, -1)
        )
        last_idx = keras.ops.argmax(masked_positions, axis=1)
        one_hot = keras.ops.one_hot(last_idx, seq_len, dtype=inputs.dtype)
        one_hot = keras.ops.expand_dims(one_hot, axis=-1)
        return keras.ops.sum(inputs * one_hot, axis=1)


class HistoryProfileEncoder(_TrainableOnlySerializationMixin, keras.layers.Layer):
    """Fixed-cost summary of a user's visits *before* the attention window (``old_ids``).

    Modes:
      - ``"sid"``: distribution of level-1 Semantic ID clusters (~11 km regions x place types
        on NY) over the older visits, plus ``log1p(#older visits)``.
      - ``"embedding"``: mean of the (fused) item embeddings of the older visits.

    The output projection is zero-initialized, so a model with a profile starts out exactly
    equal to the same model without one. Users with no older visits get a zero vector.
    """

    def __init__(self, mode: str, out_dim: int, sem_l1_codes=None, codebook_size: int = 256, **kwargs):
        super().__init__(**kwargs)
        if mode not in ("sid", "embedding"):
            raise ValueError(f"Unknown history_profile mode: {mode}")
        self._mode = mode
        self._codebook_size = int(codebook_size)
        if mode == "sid":
            if sem_l1_codes is None:
                raise ValueError("history_profile='sid' requires semantic IDs")
            self._l1 = add_static_table(self, "profile_l1_codes", np.asarray(sem_l1_codes, dtype=np.int32), dtype="int32")
            in_dim = self._codebook_size + 1  # cluster distribution + log-count
        else:
            in_dim = out_dim
        self.proj = keras.layers.Dense(out_dim, use_bias=False, kernel_initializer="zeros", name="profile_proj")
        self.proj.build((None, in_dim))
        self.built = True

    def call(self, old_ids, item_emb=None):
        valid = keras.ops.cast(keras.ops.not_equal(old_ids, 0), self.compute_dtype)  # (B, K)
        n = keras.ops.sum(valid, axis=1, keepdims=True)                              # (B, 1)
        denom = keras.ops.maximum(n, 1.0)
        if self._mode == "sid":
            codes = keras.ops.take(self._l1, old_ids, axis=0)                        # (B, K), 0 = pad
            onehot = keras.ops.one_hot(codes, self._codebook_size + 1, dtype=self.compute_dtype)[..., 1:]
            dist = keras.ops.sum(onehot * keras.ops.expand_dims(valid, -1), axis=1) / denom
            feats = keras.ops.concatenate([dist, keras.ops.log1p(n) / np.log(500.0)], axis=-1)
        else:
            e = keras.ops.cast(item_emb, self.compute_dtype)
            feats = keras.ops.sum(e * keras.ops.expand_dims(valid, -1), axis=1) / denom
        return self.proj(feats)


class ItemMetadataEncoder(_TrainableOnlySerializationMixin, keras.layers.Layer):
    """Maps item IDs to projected category, geo, and/or MiniLM title embeddings.

    Keeps frozen ``title_embs`` in ``float16``/``bfloat16`` as non-trainable variables
    so JAX never captures multi-GB tables as MLIR constants.
    """

    def __init__(
        self,
        meta: dict | None,
        title_embs,
        out_dim: int,
        semantic_ids=None,
        semantic_codebook_size: int = 256,
        gated: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._out_dim = int(out_dim)
        self._gated = bool(gated)
        self._has_meta = meta is not None
        self._has_titles = title_embs is not None
        self._has_geo = (
            meta is not None and "latitudes" in meta and "longitudes" in meta
        )
        self._has_sem = semantic_ids is not None
        table_dtype = (
            "bfloat16"
            if keras.mixed_precision.global_policy().compute_dtype == "bfloat16"
            else "float16"
        )
        if self._has_meta:
            self._cat_ids = add_static_table(self, "cat_ids", meta["category_ids"], dtype="int32")
            self._brand_ids = add_static_table(self, "brand_ids", meta["brand_ids"], dtype="int32")
            self._price_buckets = add_static_table(self, "price_buckets", meta["price_buckets"], dtype="int32")
            self.cat_emb = keras.layers.Embedding(int(meta["num_categories"]), 16, name="cat_emb")
            self.brand_emb = keras.layers.Embedding(int(meta["num_brands"]), 16, name="brand_emb")
            self.price_emb = keras.layers.Embedding(int(meta["num_price_buckets"]), 8, name="price_emb")
            self.meta_proj = keras.layers.Dense(out_dim, use_bias=False, name="meta_proj")
        if self._has_geo:
            # Multi-scale Fourier (lat, lon) features: 12 octaves (~40,000 km down to ~100 m)
            lats = np.asarray(meta["latitudes"], dtype=np.float32) * np.float32(np.pi / 180.0)
            lons = np.asarray(meta["longitudes"], dtype=np.float32) * np.float32(np.pi / 180.0)
            valid = ((lats != 0.0) | (lons != 0.0)).astype(np.float32)[:, None]
            freqs = (2.0 ** np.arange(12, dtype=np.float32))[None, :]
            lat_ang = lats[:, None] * freqs
            lon_ang = lons[:, None] * freqs
            fourier = (
                np.concatenate(
                    [np.sin(lat_ang), np.cos(lat_ang), np.sin(lon_ang), np.cos(lon_ang)],
                    axis=-1,
                )
                * valid
            )
            self._geo_fourier = add_static_table(self, "geo_fourier", fourier, dtype=table_dtype)
            self.geo_proj = keras.layers.Dense(out_dim, use_bias=False, name="geo_proj")
        if self._has_titles:
            self._title_embs = add_static_table(self, "title_embs", title_embs, dtype=table_dtype)
            self.title_proj = keras.layers.Dense(out_dim, use_bias=False, name="title_proj")
        if self._has_sem:
            sem_arr = np.asarray(semantic_ids, dtype=np.int32)
            self._num_sem_levels = int(sem_arr.shape[1])
            self._sem_ids = add_static_table(self, "sem_ids", sem_arr, dtype="int32")
            self._sem_dim = min(64, max(16, out_dim // 2))
            self.sem_embs = [
                keras.layers.Embedding(
                    int(semantic_codebook_size) + 1, self._sem_dim, name=f"sem_emb_{i}"
                )
                for i in range(self._num_sem_levels)
            ]
            self.sem_proj = keras.layers.Dense(out_dim, use_bias=False, name="sem_proj")
        if self._gated:
            self._n_comps = 1 + int(self._has_meta) + int(self._has_geo) + int(self._has_titles) + int(self._has_sem)
            self.fusion_gate = keras.layers.Dense(
                self._n_comps,
                kernel_initializer="zeros",
                bias_initializer="zeros",
                name="fusion_gate",
            )

    def build(self, input_shape):
        if self._has_meta:
            self.cat_emb.build(input_shape)
            self.brand_emb.build(input_shape)
            self.price_emb.build(input_shape)
            self.meta_proj.build((*input_shape, 40))
        if self._has_geo:
            self.geo_proj.build((*input_shape, 48))
        if self._has_titles:
            self.title_proj.build((*input_shape, int(self._title_embs.shape[-1])))
        if self._has_sem:
            for emb in self.sem_embs:
                emb.build(input_shape)
            self.sem_proj.build((*input_shape, self._num_sem_levels * self._sem_dim))
        if self._gated:
            self.fusion_gate.build((*input_shape, self._n_comps * self._out_dim))
        super().build(input_shape)

    def _parts(self, item_ids) -> list:
        parts = []
        if self._has_meta:
            c = self.cat_emb(keras.ops.take(self._cat_ids, item_ids, axis=0))
            b = self.brand_emb(keras.ops.take(self._brand_ids, item_ids, axis=0))
            p = self.price_emb(keras.ops.take(self._price_buckets, item_ids, axis=0))
            parts.append(self.meta_proj(keras.ops.concatenate([c, b, p], axis=-1)))
        if self._has_geo:
            parts.append(self.geo_proj(keras.ops.cast(keras.ops.take(self._geo_fourier, item_ids, axis=0), self.compute_dtype)))
        if self._has_titles:
            parts.append(self.title_proj(keras.ops.cast(keras.ops.take(self._title_embs, item_ids, axis=0), self.compute_dtype)))
        if self._has_sem:
            codes = keras.ops.take(self._sem_ids, item_ids, axis=0)  # (..., L)
            s_parts = [emb(codes[..., i]) for i, emb in enumerate(self.sem_embs)]
            parts.append(self.sem_proj(keras.ops.concatenate(s_parts, axis=-1)))
        return parts

    def _chunk_parts(self, start: int, end: int) -> list:
        parts = []
        if self._has_meta:
            c = self.cat_emb(self._cat_ids[start:end])
            b = self.brand_emb(self._brand_ids[start:end])
            p = self.price_emb(self._price_buckets[start:end])
            parts.append(self.meta_proj(keras.ops.concatenate([c, b, p], axis=-1)))
        if self._has_geo:
            parts.append(self.geo_proj(keras.ops.cast(self._geo_fourier[start:end], self.compute_dtype)))
        if self._has_titles:
            parts.append(self.title_proj(keras.ops.cast(self._title_embs[start:end], self.compute_dtype)))
        if self._has_sem:
            codes = self._sem_ids[start:end]
            s_parts = [emb(codes[:, i]) for i, emb in enumerate(self.sem_embs)]
            parts.append(self.sem_proj(keras.ops.concatenate(s_parts, axis=-1)))
        return parts

    def _fuse(self, base, parts):
        """Combine the ID embedding ``base`` with side-information ``parts``.

        Ungated: plain sum. Gated: per-item weights ``2 * sigmoid(W [base; parts] + b)``
        with zero-initialized ``W, b`` so training starts exactly at the plain sum.
        """
        parts = [keras.ops.cast(p, base.dtype) for p in parts]
        if not self._gated:
            out = base
            for p in parts:
                out = out + p
            return out
        comps = [base] + parts
        gates = 2.0 * keras.ops.sigmoid(self.fusion_gate(keras.ops.concatenate(comps, axis=-1)))
        gates = keras.ops.cast(gates, base.dtype)
        out = None
        for k, comp in enumerate(comps):
            term = gates[..., k : k + 1] * comp
            out = term if out is None else out + term
        return out

    def fused(self, item_ids, base):
        return self._fuse(base, self._parts(item_ids))

    def fused_chunk(self, start: int, end: int, base_chunk):
        return self._fuse(base_chunk, self._chunk_parts(start, end))

    def full_fused_table(self, base_table, chunk_size: int = 262_144):
        n = int(base_table.shape[0])
        if n <= chunk_size:
            return self.fused_chunk(0, n, base_table)
        chunks = [
            self.fused_chunk(s, min(s + chunk_size, n), base_table[s : min(s + chunk_size, n)])
            for s in range(0, n, chunk_size)
        ]
        return keras.ops.concatenate(chunks, axis=0)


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


class RelativePositionalBias(keras.layers.Layer):
    """Per-head learnable relative positional bias ``(1, H, L, L)`` (or ``(1, L, L)``)."""

    def __init__(self, initializer=None, num_heads: int = 1, **kwargs):
        super().__init__(**kwargs)
        self._initializer = initializer or keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self._num_heads = num_heads

    def build(self, inputs_shape) -> None:
        n = inputs_shape[-1]
        shape = (self._num_heads, 2 * n - 1) if self._num_heads > 1 else (2 * n - 1,)
        self._pos_biases = self.add_weight(
            shape=shape,
            initializer=self._initializer,
            trainable=True,
        )

    def call(self, inputs):
        n = keras.ops.shape(inputs)[-1]
        pos = keras.ops.arange(n, dtype="int32")
        rel_idx = keras.ops.expand_dims(pos, 1) - keras.ops.expand_dims(pos, 0) + (n - 1)
        if self._num_heads > 1:
            return keras.ops.expand_dims(keras.ops.take(self._pos_biases, rel_idx, axis=-1), axis=0)
        return keras.ops.expand_dims(keras.ops.take(self._pos_biases, rel_idx, axis=0), axis=0)


class RelativeBucketedTimeAndPositionBasedBias(keras.layers.Layer):
    """Strictly causal per-head relative log-bucketed timestamp + positional attention bias."""

    def __init__(
        self,
        num_buckets: int = 128,
        bucketization_fn=default_time_bucketization,
        ts_initializer=None,
        position_bias_layer: RelativePositionalBias | None = None,
        num_heads: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        self._bucketization_fn = bucketization_fn
        self._num_heads = num_heads
        self._ts_initializer = ts_initializer or keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self._positional_bias = position_bias_layer or RelativePositionalBias(num_heads=num_heads)

    def build(self, inputs_shape) -> None:
        shape = (self._num_heads, self._num_buckets + 1) if self._num_heads > 1 else (self._num_buckets + 1,)
        self._ts_w = self.add_weight(
            shape=shape,
            initializer=self._ts_initializer,
            trainable=True,
        )

    def time_bias(self, inputs):
        # Strictly causal pairwise delta t_i - t_j (matches eval/serving with no future leakage)
        diff = keras.ops.expand_dims(inputs, axis=2) - keras.ops.expand_dims(inputs, axis=1)
        buckets = keras.ops.clip(
            self._bucketization_fn(diff),
            x_min=0,
            x_max=self._num_buckets,
        )
        buckets = keras.ops.cast(buckets, "int32")
        if self._num_heads > 1:
            return keras.ops.transpose(keras.ops.take(self._ts_w, buckets, axis=-1), (1, 0, 2, 3))
        return keras.ops.take(self._ts_w, buckets, axis=0)

    def call(self, inputs):
        if self._positional_bias is not None:
            return keras.ops.add(self._positional_bias(inputs), self.time_bias(inputs))
        return self.time_bias(inputs)


class HSTUBlock(keras.layers.Layer):
    """Native Keras 3 Hierarchical Sequential Transduction Unit (HSTU) block.

    Implements the gated pointwise SiLU attention block from:
    "Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers
    for Generative Recommendations" (https://arxiv.org/abs/2402.17152).
    """

    def __init__(
        self,
        num_heads: int,
        use_bias: bool = False,
        activation=keras.activations.silu,
        layer_norm_epsilon: float = 1e-6,
        scaled_pointwise_attn: bool = False,
        softmax_attention: bool = False,
        dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._num_heads = num_heads
        self._use_bias = use_bias
        self._activation = activation
        self._layer_norm_eps = layer_norm_epsilon
        self._scaled_pointwise_attn = scaled_pointwise_attn
        self._use_softmax_attention = softmax_attention
        self._dropout = dropout

    def build(self, inputs_shape) -> None:
        self._input_layer_norm = keras.layers.LayerNormalization(
            epsilon=self._layer_norm_eps, name="input_layer_norm"
        )
        self._input_layer_norm.build(inputs_shape)

        hidden_dim = inputs_shape[-1]
        if hidden_dim % self._num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({self._num_heads})."
            )
        head_dim = hidden_dim // self._num_heads

        # Fused u/q/k/v projection: 1 GEMM instead of 4 per HSTU layer
        self._uqkv_dense = keras.layers.EinsumDense(
            equation="btd,dqnh->btqnh",
            output_shape=(None, 4, self._num_heads, head_dim),
            bias_axes="qnh" if self._use_bias else None,
            activation=self._activation,
            kernel_initializer=keras.initializers.GlorotUniform(),
            bias_initializer=keras.initializers.Zeros(),
            dtype=self.dtype_policy,
            name="uqkv_dense",
        )
        self._uqkv_dense.build(inputs_shape)

        self._dropout_layer = keras.layers.Dropout(self._dropout, name="attn_dropout")
        self._attn_layer_norm = keras.layers.LayerNormalization(
            axis=[-2, -1], epsilon=self._layer_norm_eps, name="attn_layer_norm"
        )
        self._attn_layer_norm.build((None, None, self._num_heads, head_dim))

        self._output_dense = keras.layers.EinsumDense(
            equation="btnh,nhd->btd",
            output_shape=(None, hidden_dim),
            bias_axes="d" if self._use_bias else None,
            kernel_initializer=keras.initializers.GlorotUniform(),
            bias_initializer=keras.initializers.Zeros(),
            dtype=self.dtype_policy,
            name="output_dense",
        )
        self._output_dense.build((None, None, self._num_heads, head_dim))

    def _pointwise_attention(self, q, k, v, attention_mask, attention_bias=None, training: bool = False):
        if self._scaled_pointwise_attn:
            q_head_dim = keras.ops.shape(q)[-1]
            q = keras.ops.divide(q, keras.ops.cast(q_head_dim**0.5, keras.ops.dtype(q)))

        qk_attn = keras.ops.einsum("bthd,bshd->bhts", q, k)
        if attention_bias is not None:
            bias_4d = (
                keras.ops.expand_dims(attention_bias, axis=1)
                if len(attention_bias.shape) == 3
                else attention_bias
            )
            qk_attn = qk_attn + keras.ops.cast(bias_4d, keras.ops.dtype(qk_attn))
        qk_attn = keras.ops.silu(qk_attn)
        if not self._scaled_pointwise_attn:
            qk_attn = qk_attn / keras.ops.cast(keras.ops.shape(q)[1], keras.ops.dtype(qk_attn))

        qk_attn = keras.ops.where(
            keras.ops.expand_dims(keras.ops.cast(attention_mask, "bool"), axis=1),
            qk_attn,
            keras.ops.zeros_like(qk_attn),
        )
        if training:
            qk_attn = self._dropout_layer(qk_attn, training=training)
        return keras.ops.einsum("bhts,bshd->bthd", qk_attn, v)

    def _softmax_attention(self, q, k, v, attention_mask, attention_bias=None, training: bool = False):
        q_head_dim = keras.ops.shape(q)[-1]
        q = keras.ops.divide(q, keras.ops.cast(q_head_dim**0.5, keras.ops.dtype(q)))
        qk_attn = keras.ops.einsum("bthd,bshd->bhts", q, k)
        if attention_bias is not None:
            bias_4d = (
                keras.ops.expand_dims(attention_bias, axis=1)
                if len(attention_bias.shape) == 3
                else attention_bias
            )
            qk_attn = qk_attn + keras.ops.cast(bias_4d, keras.ops.dtype(qk_attn))
        large_neg = -3e4 if keras.backend.standardize_dtype(keras.ops.dtype(qk_attn)) == "float16" else -1e9
        qk_attn = keras.ops.where(
            keras.ops.expand_dims(keras.ops.cast(attention_mask, "bool"), axis=1),
            qk_attn,
            keras.ops.cast(large_neg, keras.ops.dtype(qk_attn)),
        )
        qk_attn = keras.ops.softmax(qk_attn, axis=-1)
        if training:
            qk_attn = self._dropout_layer(qk_attn, training=training)
        return keras.ops.einsum("bhts,bshd->bthd", qk_attn, v)

    def call(self, inputs, attention_mask, attention_bias=None, training: bool = False, **_):
        normed = self._input_layer_norm(inputs)
        uqkv = self._uqkv_dense(normed)
        u, q, k, v = uqkv[:, :, 0], uqkv[:, :, 1], uqkv[:, :, 2], uqkv[:, :, 3]
        attn_fn = self._softmax_attention if self._use_softmax_attention else self._pointwise_attention
        attn_output = attn_fn(
            q=q,
            k=k,
            v=v,
            attention_mask=attention_mask,
            attention_bias=attention_bias,
            training=training,
        )
        gated = u * self._attn_layer_norm(attn_output)
        return self._output_dense(gated) + inputs


class PositionEmbedding(keras.layers.Layer):
    """Learnable absolute position embeddings ``(1, L, D)``."""

    def __init__(self, sequence_length: int, initializer=None, **kwargs):
        super().__init__(**kwargs)
        self._sequence_length = sequence_length
        self._initializer = initializer or keras.initializers.RandomNormal(stddev=0.02)

    def build(self, inputs_shape) -> None:
        self.embeddings = self.add_weight(
            name="embeddings",
            shape=(self._sequence_length, inputs_shape[-1]),
            initializer=self._initializer,
            trainable=True,
        )

    def call(self, inputs):
        seq_len = keras.ops.shape(inputs)[1]
        return keras.ops.cast(self.embeddings[:seq_len], inputs.dtype)


class TimestampHSTU(keras.layers.Layer):
    """Native Keras 3 HSTU encoder with metadata/action fusion, tied weights, and attention_bias."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_positions: int | None = None,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        scale_by_sqrt_dim: bool = False,
        add_head: bool = True,
        meta_encoder=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._vocab_size = vocab_size
        self._model_dim = model_dim
        self._scale_by_sqrt_dim = scale_by_sqrt_dim
        self._add_head = add_head
        self._meta_encoder = meta_encoder

        self.item_embedding = keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=model_dim,
            embeddings_initializer=keras.initializers.RandomNormal(stddev=0.02),
            dtype=self.dtype_policy,
            name="item_embedding",
        )
        self.position_embedding = (
            PositionEmbedding(
                sequence_length=max_positions,
                initializer=keras.initializers.RandomNormal(stddev=0.02),
                dtype=self.dtype_policy,
                name="position_embedding",
            )
            if max_positions is not None
            else None
        )
        self.embeddings_dropout = keras.layers.Dropout(dropout, name="embedding_dropout")
        self.decoder_blocks = [
            HSTUBlock(
                num_heads=num_heads,
                dropout=dropout,
                layer_norm_epsilon=norm_eps,
                dtype=self.dtype_policy,
                name=f"hstu_block_{i}",
            )
            for i in range(num_layers)
        ]
        self.final_norm = keras.layers.LayerNormalization(epsilon=norm_eps, name="final_norm")

    def build(self, inputs_shape) -> None:
        self.item_embedding.build(inputs_shape)
        if self.position_embedding is not None:
            self.position_embedding.build((*inputs_shape, self._model_dim))
        for block in self.decoder_blocks:
            block.build((*inputs_shape, self._model_dim))
        self.final_norm.build((*inputs_shape, self._model_dim))

    def call(
        self,
        inputs,
        padding_mask=None,
        attention_mask=None,
        mask_positions=None,
        attention_bias=None,
        action_embeddings=None,
        training: bool = False,
    ):
        embeddings = self.item_embedding(inputs)
        if self._meta_encoder is not None:
            embeddings = self._meta_encoder.fused(inputs, embeddings)
        if action_embeddings is not None:
            embeddings = embeddings + action_embeddings
        if self._scale_by_sqrt_dim:
            embeddings = embeddings * keras.ops.cast(self._model_dim**0.5, keras.ops.dtype(embeddings))
        if self.position_embedding is not None:
            embeddings = embeddings + self.position_embedding(embeddings)

        embeddings = self.embeddings_dropout(embeddings, training=training)

        if attention_mask is None:
            if padding_mask is None:
                raise ValueError("Either `attention_mask` or `padding_mask` must be set.")
            attention_mask = make_causal_mask(padding_mask, dtype="bool")

        for decoder_block in self.decoder_blocks:
            embeddings = decoder_block(
                embeddings,
                attention_mask=attention_mask,
                attention_bias=attention_bias,
                training=training,
            )

        embeddings = self.final_norm(embeddings)
        if not self._add_head:
            return embeddings
        emb_w = keras.ops.cast(self.item_embedding.embeddings, embeddings.dtype)
        return keras.ops.matmul(embeddings, keras.ops.transpose(emb_w))

    def compute_output_shape(self, inputs_shape):
        output_dim = self._vocab_size if self._add_head else self._model_dim
        return (*inputs_shape, output_dim)
