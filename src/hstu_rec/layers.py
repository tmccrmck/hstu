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


class ItemMetadataEncoder(keras.layers.Layer):
    """Maps item IDs to projected category, geo, and/or MiniLM title embeddings.

    Keeps frozen ``title_embs`` in ``float16`` on device and casts to ``float32``
    only on gathered rows to halve VRAM at multi-million POI scale.
    """

    def __init__(self, meta: dict | None, title_embs, out_dim: int, **kwargs):
        super().__init__(**kwargs)
        self._has_meta = meta is not None
        self._has_titles = title_embs is not None
        self._has_geo = (
            meta is not None and "latitudes" in meta and "longitudes" in meta
        )
        table_dtype = (
            "bfloat16"
            if keras.mixed_precision.global_policy().compute_dtype == "bfloat16"
            else "float16"
        )
        if self._has_meta:
            self._cat_ids = to_replicated_tensor(meta["category_ids"], dtype="int32")
            self._brand_ids = to_replicated_tensor(meta["brand_ids"], dtype="int32")
            self._price_buckets = to_replicated_tensor(meta["price_buckets"], dtype="int32")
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
            self._geo_fourier = to_replicated_tensor(fourier, dtype=table_dtype)
            self.geo_proj = keras.layers.Dense(out_dim, use_bias=False, name="geo_proj")
        if self._has_titles:
            self._title_embs = to_replicated_tensor(title_embs, dtype=table_dtype)
            self.title_proj = keras.layers.Dense(out_dim, use_bias=False, name="title_proj")

    def call(self, item_ids):
        out = None
        if self._has_meta:
            c = self.cat_emb(keras.ops.take(self._cat_ids, item_ids, axis=0))
            b = self.brand_emb(keras.ops.take(self._brand_ids, item_ids, axis=0))
            p = self.price_emb(keras.ops.take(self._price_buckets, item_ids, axis=0))
            out = self.meta_proj(keras.ops.concatenate([c, b, p], axis=-1))
        if self._has_geo:
            g = self.geo_proj(keras.ops.cast(keras.ops.take(self._geo_fourier, item_ids, axis=0), self.compute_dtype))
            out = g if out is None else out + g
        if self._has_titles:
            t = self.title_proj(keras.ops.cast(keras.ops.take(self._title_embs, item_ids, axis=0), self.compute_dtype))
            out = t if out is None else out + t
        return out

    def full_table(self):
        out = None
        if self._has_meta:
            c = self.cat_emb(self._cat_ids)
            b = self.brand_emb(self._brand_ids)
            p = self.price_emb(self._price_buckets)
            out = self.meta_proj(keras.ops.concatenate([c, b, p], axis=-1))
        if self._has_geo:
            g = self.geo_proj(keras.ops.cast(self._geo_fourier, self.compute_dtype))
            out = g if out is None else out + g
        if self._has_titles:
            t = self.title_proj(keras.ops.cast(self._title_embs, self.compute_dtype))
            out = t if out is None else out + t
        return out


class RelativeSpatialDistanceBias(keras.layers.Layer):
    """Log-bucketed pairwise Haversine distance attention bias ``(B, L, L)``."""

    def __init__(self, latitudes, longitudes, num_buckets: int = 32, **kwargs):
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        deg2rad = np.float32(np.pi / 180.0)
        lats = np.asarray(latitudes, dtype=np.float32)
        lons = np.asarray(longitudes, dtype=np.float32)
        self._lat_rad = to_replicated_tensor(lats * deg2rad, dtype="float32")
        self._lon_rad = to_replicated_tensor(lons * deg2rad, dtype="float32")
        self._valid = to_replicated_tensor((lats != 0.0) | (lons != 0.0), dtype="bool")

    def build(self, input_shape):
        self._dist_w = self.add_weight(
            shape=(self._num_buckets + 1,),
            initializer=keras.initializers.RandomNormal(mean=0.0, stddev=0.02),
            trainable=True,
            name="dist_w",
        )

    def call(self, input_ids):
        lat = keras.ops.take(self._lat_rad, input_ids, axis=0)
        lon = keras.ops.take(self._lon_rad, input_ids, axis=0)
        valid = keras.ops.take(self._valid, input_ids, axis=0)

        dlat = keras.ops.expand_dims(lat, 2) - keras.ops.expand_dims(lat, 1)
        dlon = keras.ops.expand_dims(lon, 2) - keras.ops.expand_dims(lon, 1)
        a = (
            keras.ops.square(keras.ops.sin(dlat * 0.5))
            + keras.ops.cos(keras.ops.expand_dims(lat, 2))
            * keras.ops.cos(keras.ops.expand_dims(lat, 1))
            * keras.ops.square(keras.ops.sin(dlon * 0.5))
        )
        a = keras.ops.clip(a, 0.0, 1.0)
        dist_km = 2.0 * 6371.0 * keras.ops.arcsin(keras.ops.sqrt(a))

        buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
        buckets = keras.ops.cast(keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32")
        pair_valid = keras.ops.logical_and(
            keras.ops.expand_dims(valid, 2), keras.ops.expand_dims(valid, 1)
        )
        buckets = keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))
        return keras.ops.take(self._dist_w, buckets, axis=0)


class CandidateDistanceBias(keras.layers.Layer):
    """User-conditioned log-bucketed Haversine distance logit bias (last-place + causal user centroid)."""

    def __init__(self, latitudes, longitudes, num_buckets: int = 32, model_dim: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        deg2rad = np.float32(np.pi / 180.0)
        lats = np.asarray(latitudes, dtype=np.float32)
        lons = np.asarray(longitudes, dtype=np.float32)
        self._lat_rad = to_replicated_tensor(lats * deg2rad, dtype="float32")
        self._lon_rad = to_replicated_tensor(lons * deg2rad, dtype="float32")
        self._valid = to_replicated_tensor((lats != 0.0) | (lons != 0.0), dtype="bool")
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
        if model_dim is not None:
            self._user_dist_proj = keras.layers.Dense(
                self._num_buckets + 1,
                use_bias=False,
                kernel_initializer="zeros",
                dtype="float32",
                name="user_dist_proj",
            )
            self._user_dist_proj.build((None, model_dim))
            self._user_centroid_proj = keras.layers.Dense(
                self._num_buckets + 1,
                use_bias=False,
                kernel_initializer="zeros",
                dtype="float32",
                name="user_centroid_proj",
            )
            self._user_centroid_proj.build((None, model_dim))
            bucket_mask = np.ones((1, self._num_buckets + 1), dtype=np.float32)
            bucket_mask[0, 0] = 0.0
            self._valid_bucket_mask = to_replicated_tensor(bucket_mask, dtype="float32")
        else:
            self._user_dist_proj = None
            self._user_centroid_proj = None
            self._valid_bucket_mask = None
        self.built = True

    def _lookup_bias(self, base_w, user_proj, buckets, user_emb=None):
        """Look up ``base_w[buckets]`` plus optional user-conditioned residual."""
        if user_emb is None or user_proj is None:
            return keras.ops.take(base_w, buckets, axis=0)
        u = keras.ops.cast(user_emb, "float32")
        table = keras.ops.expand_dims(base_w, axis=0) + user_proj(u) * self._valid_bucket_mask
        if len(buckets.shape) == 1:
            return keras.ops.squeeze(
                keras.ops.take_along_axis(table, keras.ops.expand_dims(buckets, axis=1), axis=1),
                axis=1,
            )
        return keras.ops.take_along_axis(table, buckets, axis=1)

    def prefix_centroids(self, input_ids):
        """Causal prefix centroid ``(clat, clon, cvalid)`` for ``input_ids (B, L)``."""
        lat = keras.ops.take(self._lat_rad, input_ids, axis=0)
        lon = keras.ops.take(self._lon_rad, input_ids, axis=0)
        v = keras.ops.take(self._valid, input_ids, axis=0)
        vf = keras.ops.cast(v, "float32")
        cnt = keras.ops.cumsum(vf, axis=1)
        denom = keras.ops.maximum(cnt, 1.0)
        clat = keras.ops.cumsum(lat * vf, axis=1) / denom
        clon = keras.ops.cumsum(lon * vf, axis=1) / denom
        cv = keras.ops.greater(cnt, 0.0)
        return clat, clon, cv

    def _buckets_from_coords(self, lat1, lon1, v1, lat2, lon2, v2):
        dlat = lat1 - lat2
        dlon = lon1 - lon2
        a = (
            keras.ops.square(keras.ops.sin(dlat * 0.5))
            + keras.ops.cos(lat1) * keras.ops.cos(lat2)
            * keras.ops.square(keras.ops.sin(dlon * 0.5))
        )
        a = keras.ops.clip(a, 0.0, 1.0)
        dist_km = 2.0 * 6371.0 * keras.ops.arcsin(keras.ops.sqrt(a))
        buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
        buckets = keras.ops.cast(keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32")
        pair_valid = keras.ops.logical_and(v1, v2)
        return keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))

    def score_pairs(self, anchor_ids, target_ids, clat=None, clon=None, cv=None, user_emb=None):
        lat1 = keras.ops.take(self._lat_rad, anchor_ids, axis=0)
        lon1 = keras.ops.take(self._lon_rad, anchor_ids, axis=0)
        v1 = keras.ops.take(self._valid, anchor_ids, axis=0)
        lat2 = keras.ops.take(self._lat_rad, target_ids, axis=0)
        lon2 = keras.ops.take(self._lon_rad, target_ids, axis=0)
        v2 = keras.ops.take(self._valid, target_ids, axis=0)
        b = self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb)
        if clat is not None:
            cb = self._buckets_from_coords(clat, clon, cv, lat2, lon2, v2)
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb
            )
        return keras.ops.expand_dims(bias, axis=-1)

    def score_matrix(self, anchor_ids, cand_ids, clat=None, clon=None, cv=None, user_emb=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, cand_ids, axis=0), 0)
        lon2 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, cand_ids, axis=0), 0)
        v2 = keras.ops.expand_dims(keras.ops.take(self._valid, cand_ids, axis=0), 0)
        b = self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb
            )
        return bias

    def score_per_pos(self, anchor_ids, cand_ids_2d, clat=None, clon=None, cv=None, user_emb=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.take(self._lat_rad, cand_ids_2d, axis=0)
        lon2 = keras.ops.take(self._lon_rad, cand_ids_2d, axis=0)
        v2 = keras.ops.take(self._valid, cand_ids_2d, axis=0)
        b = self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb
            )
        return bias

    def score_all(self, anchor_ids, clat=None, clon=None, cv=None, user_emb=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.expand_dims(self._lat_rad, 0)
        lon2 = keras.ops.expand_dims(self._lon_rad, 0)
        v2 = keras.ops.expand_dims(self._valid, 0)
        b = self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2)
        bias = self._lookup_bias(self._dist_w, self._user_dist_proj, b, user_emb=user_emb)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + self._lookup_bias(
                self._centroid_dist_w, self._user_centroid_proj, cb, user_emb=user_emb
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
        clat_2d, clon_2d, cv_2d = self.prefix_centroids(inputs)
        return self.score_all(
            last_item_ids,
            clat=clat_2d[:, -1],
            clon=clon_2d[:, -1],
            cv=cv_2d[:, -1],
            user_emb=user_emb,
        )


class RelativePositionalBias(keras.layers.Layer):
    """Learnable relative positional bias ``(1, L, L)`` for HSTU attention."""

    def __init__(self, initializer=None, **kwargs):
        super().__init__(**kwargs)
        self._initializer = initializer or keras.initializers.RandomNormal(mean=0.0, stddev=0.02)

    def build(self, inputs_shape) -> None:
        self._pos_biases = self.add_weight(
            shape=(2 * inputs_shape[-1] - 1,),
            initializer=self._initializer,
            trainable=True,
        )

    def call(self, inputs):
        n = keras.ops.shape(inputs)[-1]
        tiled = keras.ops.tile(keras.ops.pad(self._pos_biases[: 2 * n - 1], [0, n]), (n,))
        full = keras.ops.reshape(tiled[..., :-n], (1, n, 3 * n - 2))
        excess = (2 * n - 1) // 2
        return full[:, :, excess:-excess]


class RelativeBucketedTimeAndPositionBasedBias(keras.layers.Layer):
    """Relative log-bucketed timestamp + positional attention bias ``(B, L, L)``."""

    def __init__(
        self,
        num_buckets: int = 128,
        bucketization_fn=default_time_bucketization,
        ts_initializer=None,
        position_bias_layer: RelativePositionalBias | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._num_buckets = num_buckets
        self._bucketization_fn = bucketization_fn
        self._ts_initializer = ts_initializer or keras.initializers.RandomNormal(mean=0.0, stddev=0.02)
        self._positional_bias = position_bias_layer or RelativePositionalBias()

    def build(self, inputs_shape) -> None:
        self._ts_w = self.add_weight(
            shape=(self._num_buckets + 1,),
            initializer=self._ts_initializer,
            trainable=True,
        )

    def time_bias(self, inputs):
        b_size, n = keras.ops.shape(inputs)
        ext_ts = keras.ops.concatenate([inputs, inputs[:, n - 1 : n]], axis=1)
        diff = keras.ops.expand_dims(ext_ts[:, 1:], axis=2) - keras.ops.expand_dims(ext_ts[:, :-1], axis=1)
        buckets = keras.ops.clip(
            self._bucketization_fn(diff),
            x_min=0,
            x_max=self._num_buckets,
        )
        buckets = keras.ops.cast(buckets, "int32")
        rel_ts_bias = keras.ops.take(self._ts_w, buckets, axis=0)
        return keras.ops.reshape(rel_ts_bias, (b_size, n, n))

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
        head_dim = hidden_dim // self._num_heads

        def _make_proj(name: str):
            layer = keras.layers.EinsumDense(
                equation="btd,dnh->btnh",
                output_shape=(None, self._num_heads, head_dim),
                bias_axes="nh" if self._use_bias else None,
                activation=self._activation,
                kernel_initializer=keras.initializers.GlorotUniform(),
                bias_initializer=keras.initializers.Zeros(),
                dtype=self.dtype_policy,
                name=name,
            )
            layer.build(inputs_shape)
            return layer

        self._u_dense = _make_proj("u_dense")
        self._q_dense = _make_proj("q_dense")
        self._k_dense = _make_proj("k_dense")
        self._v_dense = _make_proj("v_dense")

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
            qk_attn = qk_attn + keras.ops.cast(
                keras.ops.expand_dims(attention_bias, axis=1), keras.ops.dtype(qk_attn)
            )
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
            qk_attn = qk_attn + keras.ops.cast(
                keras.ops.expand_dims(attention_bias, axis=1), keras.ops.dtype(qk_attn)
            )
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
        u = self._u_dense(normed)
        q = self._q_dense(normed)
        k = self._k_dense(normed)
        v = self._v_dense(normed)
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
            embeddings = embeddings + self._meta_encoder(inputs)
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
            attention_mask = make_causal_mask(padding_mask)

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
