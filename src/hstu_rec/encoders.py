"""Item metadata, Semantic ID, and long-history profile encoders."""
from __future__ import annotations

import keras
import numpy as np

from hstu_rec.static_tables import _TrainableOnlySerializationMixin, add_static_table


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
            self._l1 = add_static_table(
                self, "profile_l1_codes", np.asarray(sem_l1_codes, dtype=np.int32), dtype="int32"
            )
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
    """Maps item IDs to projected category, geo, Semantic ID, and/or MiniLM title embeddings.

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
            parts.append(
                self.geo_proj(keras.ops.cast(keras.ops.take(self._geo_fourier, item_ids, axis=0), self.compute_dtype))
            )
        if self._has_titles:
            parts.append(
                self.title_proj(keras.ops.cast(keras.ops.take(self._title_embs, item_ids, axis=0), self.compute_dtype))
            )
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
