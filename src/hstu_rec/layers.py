"""Reusable Keras 3 layers for spatio-temporal HSTU POI recommendation."""
from __future__ import annotations

import keras
import keras_hub
import numpy as np
from recml.layers.keras import utils as hstu_utils
from recml.layers.keras.hstu import HSTU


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
    """Log-bucketed Haversine distance logit bias (last-place + causal user centroid)."""

    def __init__(self, latitudes, longitudes, num_buckets: int = 32, **kwargs):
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
        self.built = True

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

    def score_pairs(self, anchor_ids, target_ids, clat=None, clon=None, cv=None):
        lat1 = keras.ops.take(self._lat_rad, anchor_ids, axis=0)
        lon1 = keras.ops.take(self._lon_rad, anchor_ids, axis=0)
        v1 = keras.ops.take(self._valid, anchor_ids, axis=0)
        lat2 = keras.ops.take(self._lat_rad, target_ids, axis=0)
        lon2 = keras.ops.take(self._lon_rad, target_ids, axis=0)
        v2 = keras.ops.take(self._valid, target_ids, axis=0)
        bias = keras.ops.take(self._dist_w, self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2), axis=0)
        if clat is not None:
            cb = self._buckets_from_coords(clat, clon, cv, lat2, lon2, v2)
            bias = bias + keras.ops.take(self._centroid_dist_w, cb, axis=0)
        return keras.ops.expand_dims(bias, axis=-1)

    def score_matrix(self, anchor_ids, cand_ids, clat=None, clon=None, cv=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, cand_ids, axis=0), 0)
        lon2 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, cand_ids, axis=0), 0)
        v2 = keras.ops.expand_dims(keras.ops.take(self._valid, cand_ids, axis=0), 0)
        bias = keras.ops.take(self._dist_w, self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2), axis=0)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + keras.ops.take(self._centroid_dist_w, cb, axis=0)
        return bias

    def score_per_pos(self, anchor_ids, cand_ids_2d, clat=None, clon=None, cv=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.take(self._lat_rad, cand_ids_2d, axis=0)
        lon2 = keras.ops.take(self._lon_rad, cand_ids_2d, axis=0)
        v2 = keras.ops.take(self._valid, cand_ids_2d, axis=0)
        bias = keras.ops.take(self._dist_w, self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2), axis=0)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + keras.ops.take(self._centroid_dist_w, cb, axis=0)
        return bias

    def score_all(self, anchor_ids, clat=None, clon=None, cv=None):
        lat1 = keras.ops.expand_dims(keras.ops.take(self._lat_rad, anchor_ids, axis=0), 1)
        lon1 = keras.ops.expand_dims(keras.ops.take(self._lon_rad, anchor_ids, axis=0), 1)
        v1 = keras.ops.expand_dims(keras.ops.take(self._valid, anchor_ids, axis=0), 1)
        lat2 = keras.ops.expand_dims(self._lat_rad, 0)
        lon2 = keras.ops.expand_dims(self._lon_rad, 0)
        v2 = keras.ops.expand_dims(self._valid, 0)
        bias = keras.ops.take(self._dist_w, self._buckets_from_coords(lat1, lon1, v1, lat2, lon2, v2), axis=0)
        if clat is not None:
            cb = self._buckets_from_coords(
                keras.ops.expand_dims(clat, 1),
                keras.ops.expand_dims(clon, 1),
                keras.ops.expand_dims(cv, 1),
                lat2, lon2, v2,
            )
            bias = bias + keras.ops.take(self._centroid_dist_w, cb, axis=0)
        return bias

    def call(self, inputs):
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
        )


class TimestampHSTU(HSTU):
    """RecML HSTU subclass fixing attention_bias forwarding, duplicate final_norm, and tie_weights."""

    def __init__(self, meta_encoder=None, **kwargs):
        super().__init__(**kwargs)
        self._meta_encoder = meta_encoder
        self.item_embedding = keras_hub.layers.ReversibleEmbedding(
            input_dim=self._vocab_size,
            output_dim=self._model_dim,
            embeddings_initializer=keras.initializers.RandomNormal(stddev=0.02),
            dtype=self.dtype_policy,
            reverse_dtype=self.compute_dtype,
            tie_weights=True,
            name="item_embedding",
        )

    def call(
        self,
        inputs,
        padding_mask=None,
        attention_mask=None,
        mask_positions=None,
        attention_bias=None,
        action_embeddings=None,
        training=False,
    ):
        embeddings = self.item_embedding(inputs)
        if self._meta_encoder is not None:
            embeddings = embeddings + self._meta_encoder(inputs)
        if action_embeddings is not None:
            embeddings = embeddings + action_embeddings
        if self._scale_by_sqrt_dim:
            embeddings *= keras.ops.cast(self._model_dim ** 0.5, keras.ops.dtype(embeddings))
        if self.position_embedding is not None:
            embeddings += self.position_embedding(embeddings)

        embeddings = self.embeddings_dropout(embeddings, training=training)

        if attention_mask is None:
            if padding_mask is None:
                raise ValueError("Either `attention_mask` or `padding_mask` must be set.")
            attention_mask = hstu_utils.make_causal_mask(padding_mask)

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
        return self.item_embedding(embeddings, reverse=True)
