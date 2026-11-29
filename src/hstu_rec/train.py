from __future__ import annotations

import argparse
import os
from pathlib import Path


def _l2_normalize(x, eps: float = 1e-6):
    """L2-normalise along the last dimension (matches RecML norm_embedding_post_processor)."""
    import keras

    norm = keras.ops.sqrt(keras.ops.sum(keras.ops.square(x), axis=-1, keepdims=True) + eps)
    return x / norm


def _sampled_softmax_loss(
    emb_table,
    user_emb,
    targets,
    num_sampled,
    seed=None,
    temperature: float = 0.05,
    embed_fn=None,
    vocab_size: int | None = None,
    use_in_batch_negatives: bool = False,
    item_probs=None,
    anchor_ids=None,
    cand_dist_bias=None,
    geo_neighbors=None,
    num_geo_negatives: int = 0,
):
    """Sampled softmax loss with L2-normalised cosine similarity (backend-agnostic).

    Supports both single-position ``(batch, model_dim)`` / ``(batch,)`` and
    all-position causal ``(batch, seq_len, model_dim)`` / ``(batch, seq_len)``.
    Positions where ``targets == 0`` (padding) are masked out of the loss.

    Optionally augments uniform negatives with in-batch negatives (the last
    target per sequence) and applies log-Q popularity bias correction when
    ``item_probs`` is provided.

    Args:
        emb_table:   float tensor ``(vocab_size+1, model_dim)`` (used if ``embed_fn`` is None)
        user_emb:    float tensor ``(..., model_dim)`` (already L2-normalised)
        targets:     int tensor   ``(...)`` — 1-indexed true item IDs (0 = padding)
        num_sampled: number of uniformly-sampled negatives per step
        seed:        ``keras.random.SeedGenerator`` (required for JAX tracing)
        temperature: softmax temperature scaling cosine similarities
        embed_fn:    optional callable ``ids -> (..., model_dim)`` for metadata-fused embeddings
        vocab_size:  total embedding table rows (``vocab_size + 1``); inferred from ``emb_table`` if None
        use_in_batch_negatives: if True, append in-batch target items as extra negatives
        item_probs:  optional float32 tensor ``(vocab_size+1,)`` of unigram training probabilities
                     for log-Q popularity correction of in-batch negatives

    Returns:
        Scalar mean loss over non-padding positions.
    """
    import keras

    if vocab_size is None:
        vocab_size = keras.ops.shape(emb_table)[0]
    model_dim = keras.ops.shape(user_emb)[-1]

    def _lookup(ids):
        if embed_fn is not None:
            return embed_fn(ids)
        return keras.ops.take(emb_table, ids, axis=0)

    # Flatten leading dims (batch,) or (batch, seq_len) → (N,)
    flat_user = keras.ops.reshape(user_emb, (-1, model_dim))
    flat_targets = keras.ops.reshape(targets, (-1,))
    n_pos = keras.ops.shape(flat_targets)[0]

    # Sample negatives uniformly from real item IDs 1..vocab_size-1 (skip padding 0)
    sampled_ids = keras.random.randint(
        shape=(num_sampled,), minval=1, maxval=vocab_size, dtype="int32", seed=seed
    )

    # True item logits: cosine(user_emb[i], item_emb[targets[i]]) / tau  → (N, 1)
    true_emb = _l2_normalize(_lookup(flat_targets))
    true_logits = keras.ops.sum(flat_user * true_emb, axis=-1, keepdims=True) / temperature

    # Uniformly-sampled negative logits: (N, num_sampled)
    sampled_emb = _l2_normalize(_lookup(sampled_ids))
    neg_ids = sampled_ids
    neg_logits = keras.ops.matmul(flat_user, keras.ops.transpose(sampled_emb)) / temperature

    if use_in_batch_negatives:
        # Take the rightmost target per sequence (static shape (B,), always real under 5-core)
        if len(targets.shape) == 2:
            in_batch_ids = targets[:, -1]
        else:
            in_batch_ids = flat_targets
        in_batch_emb = _l2_normalize(_lookup(in_batch_ids))
        in_batch_logits = (
            keras.ops.matmul(flat_user, keras.ops.transpose(in_batch_emb)) / temperature
        )
        # Mask any padding IDs in the in-batch pool
        in_batch_pad = keras.ops.expand_dims(keras.ops.equal(in_batch_ids, 0), axis=0)
        in_batch_logits = keras.ops.where(in_batch_pad, -1e9, in_batch_logits)

        # Log-Q popularity correction relative to uniform prior 1/(V-1)
        if item_probs is not None:
            probs = keras.ops.take(item_probs, in_batch_ids, axis=0)
            num_real = keras.ops.cast(vocab_size - 1, "float32")
            log_q_correction = keras.ops.log(keras.ops.maximum(probs * num_real, 1e-6))
            in_batch_logits = in_batch_logits - keras.ops.expand_dims(log_q_correction, axis=0)

        neg_ids = keras.ops.concatenate([sampled_ids, in_batch_ids], axis=0)
        neg_logits = keras.ops.concatenate([neg_logits, in_batch_logits], axis=1)

    # Mask accidental hits where a negative equals the position's true target
    accidental_hits = keras.ops.equal(
        keras.ops.expand_dims(neg_ids, axis=0),
        keras.ops.expand_dims(flat_targets, axis=1),
    )

    flat_anchors = keras.ops.reshape(anchor_ids, (-1,)) if anchor_ids is not None else None
    clat = clon = cv = None
    if cand_dist_bias is not None and anchor_ids is not None:
        if len(anchor_ids.shape) == 2:
            clat_2d, clon_2d, cv_2d = cand_dist_bias.prefix_centroids(anchor_ids)
            clat = keras.ops.reshape(clat_2d, (-1,))
            clon = keras.ops.reshape(clon_2d, (-1,))
            cv = keras.ops.reshape(cv_2d, (-1,))
        true_logits = true_logits + cand_dist_bias.score_pairs(
            flat_anchors, flat_targets, clat=clat, clon=clon, cv=cv
        )
        neg_logits = neg_logits + cand_dist_bias.score_matrix(
            flat_anchors, neg_ids, clat=clat, clon=clon, cv=cv
        )

    neg_logits = keras.ops.where(accidental_hits, -1e9, neg_logits)

    logit_parts = [true_logits, neg_logits]

    # Hard geo-local negatives: sample G nearby POIs per position from precomputed KD-tree
    if geo_neighbors is not None and num_geo_negatives > 0 and flat_anchors is not None:
        k_pool = keras.ops.shape(geo_neighbors)[1]
        col_idx = keras.random.randint(
            shape=(n_pos, num_geo_negatives), minval=0, maxval=k_pool, dtype="int32", seed=seed
        )
        anchor_nbrs = keras.ops.take(geo_neighbors, flat_anchors, axis=0)  # (N, k_pool)
        geo_neg_ids = keras.ops.take_along_axis(anchor_nbrs, col_idx, axis=1)  # (N, G)
        geo_neg_emb = _l2_normalize(_lookup(geo_neg_ids))  # (N, G, D)
        geo_neg_logits = (
            keras.ops.sum(keras.ops.expand_dims(flat_user, axis=1) * geo_neg_emb, axis=-1)
            / temperature
        )
        if cand_dist_bias is not None:
            geo_neg_logits = geo_neg_logits + cand_dist_bias.score_per_pos(
                flat_anchors, geo_neg_ids, clat=clat, clon=clon, cv=cv
            )
        geo_invalid = keras.ops.logical_or(
            keras.ops.equal(geo_neg_ids, 0),
            keras.ops.equal(geo_neg_ids, keras.ops.expand_dims(flat_targets, axis=1)),
        )
        geo_neg_logits = keras.ops.where(geo_invalid, -1e9, geo_neg_logits)
        logit_parts.append(geo_neg_logits)

    # True item is always at position 0  → label is always 0
    all_logits = keras.ops.concatenate(logit_parts, axis=1)
    labels = keras.ops.zeros((n_pos,), dtype="int32")

    per_pos_loss = keras.losses.sparse_categorical_crossentropy(
        labels, all_logits, from_logits=True
    )
    valid_mask = keras.ops.cast(keras.ops.not_equal(flat_targets, 0), per_pos_loss.dtype)
    return keras.ops.sum(per_pos_loss * valid_mask) / keras.ops.maximum(
        keras.ops.sum(valid_mask), 1.0
    )


class LastNonPaddingToken:
    """Keras layer: extracts the hidden state at the last non-padding position.

    Padding token ID is 0.  Given HSTU output ``(batch, seq_len, dim)`` and
    the original ``input_ids`` ``(batch, seq_len)``, returns the slice at the
    last non-zero position per example → ``(batch, dim)``.
    """

    def __new__(cls, **kwargs):
        import keras

        class _LastNonPaddingToken(keras.layers.Layer):
            def call(self, inputs, input_ids):
                import keras as _keras

                mask = _keras.ops.cast(
                    _keras.ops.not_equal(input_ids, 0), dtype="int32"
                )  # (batch, seq_len)

                seq_len = _keras.ops.shape(input_ids)[1]
                positions = _keras.ops.arange(seq_len, dtype="int32")

                masked_positions = _keras.ops.where(
                    _keras.ops.cast(mask, "bool"),
                    positions,
                    _keras.ops.full_like(positions, -1),
                )  # (batch, seq_len)

                last_idx = _keras.ops.argmax(masked_positions, axis=1)  # (batch,)

                one_hot = _keras.ops.one_hot(
                    last_idx, seq_len, dtype=inputs.dtype
                )  # (batch, seq_len)
                one_hot = _keras.ops.expand_dims(one_hot, axis=-1)  # (batch, seq_len, 1)
                return _keras.ops.sum(inputs * one_hot, axis=1)  # (batch, dim)

        return _LastNonPaddingToken(**kwargs)


def build_model(
    vocab_size: int,
    max_sequence_length: int,
    model_dim: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    num_sampled: int = 10000,
    use_timestamps: bool = False,
    train_steps: int | None = None,
    use_in_batch_negatives: bool = False,
    item_probs=None,
    item_metadata: dict | None = None,
    use_ratings: bool = False,
    title_embeddings=None,
    use_spatial_bias: bool = False,
    use_periodic_time: bool = False,
    use_candidate_distance_bias: bool = False,
    num_geo_negatives: int = 0,
) -> "keras.Model":
    """Build and compile the HSTU next-item prediction model.

    Training uses all-position causal sampled softmax (``num_sampled`` negatives
    per step, optionally augmented with log-Q-corrected in-batch negatives).
    Evaluation uses full-vocabulary cosine logits and tracks NDCG@10 + HR@10.

    Args:
        vocab_size: Number of real items (padding token 0 is excluded).
        max_sequence_length: Length of ``input_ids`` sequences.
        model_dim: Embedding / hidden dimension.
        num_heads: HSTU attention heads.
        num_layers: HSTU blocks.
        dropout: Dropout rate.
        learning_rate: Peak AdamW learning rate.
        num_sampled: Uniform negative samples per training step.
        use_timestamps: Whether to add relative bucketed time attention bias.
        train_steps: Total training steps for CosineDecay with 5% warmup (None = constant LR).
        use_in_batch_negatives: Whether to include in-batch target items as negatives.
        item_probs: Optional ``(vocab_size+1,)`` float32 array of training item probabilities.
        item_metadata: Optional dict from ``load_item_metadata()`` to fuse category/brand/price.

    Returns:
        Compiled Keras model.
    """
    import keras
    import keras_hub
    import numpy as np
    from recml.layers.keras.hstu import HSTU
    from recml.layers.keras import utils as hstu_utils
    from hstu_rec.metrics import HRAtK, NDCGAtK

    vocab_size_with_pad = vocab_size + 1  # index 0 = padding
    probs_tensor = (
        keras.ops.convert_to_tensor(item_probs, dtype="float32")
        if item_probs is not None
        else None
    )
    geo_neighbors_tensor = (
        keras.ops.convert_to_tensor(item_metadata["geo_neighbors"], dtype="int32")
        if (item_metadata is not None and "geo_neighbors" in item_metadata and num_geo_negatives > 0)
        else None
    )

    class _ItemMetadataEncoder(keras.layers.Layer):
        """Maps item IDs to projected metadata, Fourier geo, and/or title semantic embeddings."""

        def __init__(self, meta: dict | None, title_embs, out_dim: int, **kwargs):
            super().__init__(**kwargs)
            self._has_meta = meta is not None
            self._has_titles = title_embs is not None
            self._has_geo = (
                meta is not None and "latitudes" in meta and "longitudes" in meta
            )
            if self._has_meta:
                self._cat_ids = keras.ops.convert_to_tensor(meta["category_ids"], dtype="int32")
                self._brand_ids = keras.ops.convert_to_tensor(meta["brand_ids"], dtype="int32")
                self._price_buckets = keras.ops.convert_to_tensor(meta["price_buckets"], dtype="int32")
                self.cat_emb = keras.layers.Embedding(
                    int(meta["num_categories"]), 16, name="cat_emb"
                )
                self.brand_emb = keras.layers.Embedding(
                    int(meta["num_brands"]), 16, name="brand_emb"
                )
                self.price_emb = keras.layers.Embedding(
                    int(meta["num_price_buckets"]), 8, name="price_emb"
                )
                self.meta_proj = keras.layers.Dense(out_dim, use_bias=False, name="meta_proj")
            if self._has_geo:
                # Multi-scale Fourier (lat, lon) features: 12 octaves (~40,000 km down to ~100 m)
                lats = np.asarray(meta["latitudes"], dtype=np.float32) * np.float32(np.pi / 180.0)
                lons = np.asarray(meta["longitudes"], dtype=np.float32) * np.float32(np.pi / 180.0)
                valid = ((lats != 0.0) | (lons != 0.0)).astype(np.float32)[:, None]
                freqs = (2.0 ** np.arange(12, dtype=np.float32))[None, :]  # (1, 12)
                lat_ang = lats[:, None] * freqs
                lon_ang = lons[:, None] * freqs
                fourier = np.concatenate(
                    [np.sin(lat_ang), np.cos(lat_ang), np.sin(lon_ang), np.cos(lon_ang)],
                    axis=-1,
                ) * valid  # (vocab_size+1, 48)
                self._geo_fourier = keras.ops.convert_to_tensor(fourier, dtype="float32")
                self.geo_proj = keras.layers.Dense(out_dim, use_bias=False, name="geo_proj")
            if self._has_titles:
                self._title_embs = keras.ops.convert_to_tensor(title_embs, dtype="float32")
                self.title_proj = keras.layers.Dense(out_dim, use_bias=False, name="title_proj")

        def call(self, item_ids):
            out = None
            if self._has_meta:
                c = self.cat_emb(keras.ops.take(self._cat_ids, item_ids, axis=0))
                b = self.brand_emb(keras.ops.take(self._brand_ids, item_ids, axis=0))
                p = self.price_emb(keras.ops.take(self._price_buckets, item_ids, axis=0))
                out = self.meta_proj(keras.ops.concatenate([c, b, p], axis=-1))
            if self._has_geo:
                g = self.geo_proj(keras.ops.take(self._geo_fourier, item_ids, axis=0))
                out = g if out is None else out + g
            if self._has_titles:
                t = self.title_proj(keras.ops.take(self._title_embs, item_ids, axis=0))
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
                g = self.geo_proj(self._geo_fourier)
                out = g if out is None else out + g
            if self._has_titles:
                t = self.title_proj(self._title_embs)
                out = t if out is None else out + t
            return out

    class _CandidateDistanceBias(keras.layers.Layer):
        """Log-bucketed Haversine distance logit bias (last-place + causal user centroid)."""

        def __init__(self, latitudes, longitudes, num_buckets: int = 32, **kwargs):
            super().__init__(**kwargs)
            self._num_buckets = num_buckets
            deg2rad = np.float32(np.pi / 180.0)
            lats = np.asarray(latitudes, dtype=np.float32)
            lons = np.asarray(longitudes, dtype=np.float32)
            self._lat_rad = keras.ops.convert_to_tensor(lats * deg2rad, dtype="float32")
            self._lon_rad = keras.ops.convert_to_tensor(lons * deg2rad, dtype="float32")
            self._valid = keras.ops.convert_to_tensor((lats != 0.0) | (lons != 0.0), dtype="bool")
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
            buckets = keras.ops.cast(
                keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32"
            )
            pair_valid = keras.ops.logical_and(v1, v2)
            return keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))

        def score_pairs(self, anchor_ids, target_ids, clat=None, clon=None, cv=None):
            """Paired bias ``(N, 1)`` for ``(anchor_ids[i], target_ids[i])``."""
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
            """Matrix bias ``(N, M)`` for ``(anchor_ids[i], cand_ids[j])``."""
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
            """Per-position bias ``(N, G)`` for ``(anchor_ids[i], cand_ids_2d[i, g])``."""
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
            """Full-vocab bias ``(B, V)`` for eval/inference."""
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
            # inputs is input_ids (B, L)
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

    class _RelativeSpatialDistanceBias(keras.layers.Layer):
        """Log-bucketed pairwise Haversine distance attention bias ``(B, L, L)``."""

        def __init__(self, latitudes, longitudes, num_buckets: int = 32, **kwargs):
            super().__init__(**kwargs)
            self._num_buckets = num_buckets
            deg2rad = np.float32(np.pi / 180.0)
            lats = np.asarray(latitudes, dtype=np.float32)
            lons = np.asarray(longitudes, dtype=np.float32)
            self._lat_rad = keras.ops.convert_to_tensor(lats * deg2rad, dtype="float32")
            self._lon_rad = keras.ops.convert_to_tensor(lons * deg2rad, dtype="float32")
            self._valid = keras.ops.convert_to_tensor((lats != 0.0) | (lons != 0.0), dtype="bool")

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

            # Log2 buckets: 100m→1, 300m→2, 1km→3, 5km→5, 50km→9, 1000km→13
            buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
            buckets = keras.ops.cast(
                keras.ops.clip(buckets, 1.0, float(self._num_buckets)), "int32"
            )
            pair_valid = keras.ops.logical_and(
                keras.ops.expand_dims(valid, 2), keras.ops.expand_dims(valid, 1)
            )
            buckets = keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))
            return keras.ops.take(self._dist_w, buckets, axis=0)

    # Thin HSTU subclass fixing three upstream RecML issues:
    # 1. Forwards attention_bias to each HSTUBlock (upstream HSTU.call omits it).
    # 2. Removes duplicate pre-block self.final_norm call.
    # 3. Uses tie_weights=True on item_embedding to avoid allocating a dead 2x
    #    reverse_embeddings table when add_head=False.
    class _TimestampHSTU(HSTU):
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
                embeddings *= keras.ops.cast(
                    self._model_dim ** 0.5, keras.ops.dtype(embeddings)
                )
            if self.position_embedding is not None:
                embeddings += self.position_embedding(embeddings)

            embeddings = self.embeddings_dropout(embeddings, training=training)

            if attention_mask is None:
                if padding_mask is None:
                    raise ValueError(
                        "Either `attention_mask` or `padding_mask` must be set."
                    )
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

    class HSTURecommender(keras.Model):
        """HSTU recommender with all-position sampled softmax training and NDCG@10/HR@10 eval."""

        def __init__(self):
            super().__init__(name="hstu_rec")
            self._vocab_size = vocab_size
            self._model_dim = model_dim
            self.meta_encoder = (
                _ItemMetadataEncoder(
                    item_metadata, title_embeddings, model_dim, name="item_metadata"
                )
                if (item_metadata is not None or title_embeddings is not None)
                else None
            )
            self.rating_embedding = (
                keras.layers.Embedding(6, model_dim, name="rating_embedding")
                if use_ratings
                else None
            )
            self.hour_embedding = (
                keras.layers.Embedding(24, model_dim, name="hour_embedding")
                if use_periodic_time
                else None
            )
            self.dow_embedding = (
                keras.layers.Embedding(7, model_dim, name="dow_embedding")
                if use_periodic_time
                else None
            )
            has_coords = (
                item_metadata is not None
                and "latitudes" in item_metadata
                and "longitudes" in item_metadata
            )
            self.spatial_bias = (
                _RelativeSpatialDistanceBias(
                    item_metadata["latitudes"],
                    item_metadata["longitudes"],
                    name="spatial_bias",
                )
                if (use_spatial_bias and has_coords)
                else None
            )
            self.cand_dist_bias = (
                _CandidateDistanceBias(
                    item_metadata["latitudes"],
                    item_metadata["longitudes"],
                    name="cand_dist_bias",
                )
                if (use_candidate_distance_bias and has_coords)
                else None
            )
            self.hstu = _TimestampHSTU(
                meta_encoder=self.meta_encoder,
                vocab_size=vocab_size_with_pad,
                max_positions=max_sequence_length,
                model_dim=model_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                dropout=dropout,
                add_head=False,  # keep model_dim output; we project manually
                name="hstu",
            )
            if use_timestamps:
                from recml.layers.keras.hstu import RelativeBucketedTimeAndPositionBasedBias
                self.time_bias = RelativeBucketedTimeAndPositionBasedBias(
                    name="time_bias"
                )
            else:
                self.time_bias = None
            self.last_token = LastNonPaddingToken(name="last_token")
            self._seed_generator = keras.random.SeedGenerator()
            self._loss_tracker = keras.metrics.Mean(name="loss")
            self._ndcg_metric = NDCGAtK(k=10)
            self._hr_metric = HRAtK(k=10)

        @property
        def embedding_table(self):
            """Base item embedding matrix ``(vocab_size+1, model_dim)``."""
            return self.hstu.item_embedding.embeddings

        def embed_items(self, item_ids):
            """Fused item embeddings (ID + optional metadata) for arbitrary item IDs."""
            emb = keras.ops.take(self.embedding_table, item_ids, axis=0)
            if self.meta_encoder is not None:
                emb = emb + self.meta_encoder(item_ids)
            return emb

        def full_embedding_table(self):
            """Full ``(vocab_size+1, model_dim)`` item table for eval/inference."""
            table = self.embedding_table
            if self.meta_encoder is not None:
                table = table + self.meta_encoder.full_table()
            return table

        def call(self, inputs, training=False):
            """Forward pass.

            Returns:
                training=True:  all-position user embeddings ``(batch, seq_len, model_dim)``
                training=False: full logits ``(batch, vocab_size+1)`` with padding col 0 masked
            """
            input_ids = inputs["input_ids"]
            padding_mask = keras.ops.cast(input_ids, "bool")

            attention_bias = None
            if self.time_bias is not None:
                timestamps = keras.ops.cast(inputs["timestamps"], "int32")
                attention_bias = self.time_bias(timestamps)
            if self.spatial_bias is not None:
                sp_bias = self.spatial_bias(input_ids)
                attention_bias = sp_bias if attention_bias is None else attention_bias + sp_bias

            action_embeddings = None
            mask_f = keras.ops.cast(keras.ops.expand_dims(padding_mask, -1), "float32")
            if self.rating_embedding is not None:
                ratings = keras.ops.cast(inputs["ratings"], "int32")
                action_embeddings = self.rating_embedding(ratings) * mask_f
            if self.hour_embedding is not None:
                ts = keras.ops.cast(inputs["timestamps"], "int32")
                hours = keras.ops.mod(keras.ops.floor_divide(ts, 3600), 24)
                dows = keras.ops.mod(keras.ops.floor_divide(ts, 86400) + 4, 7)
                periodic = (self.hour_embedding(hours) + self.dow_embedding(dows)) * mask_f
                action_embeddings = (
                    periodic if action_embeddings is None else action_embeddings + periodic
                )

            seq_out = self.hstu(
                input_ids,
                padding_mask=padding_mask,
                attention_bias=attention_bias,
                action_embeddings=action_embeddings,
                training=training,
            )
            if training:
                return _l2_normalize(seq_out)
            user_emb = _l2_normalize(self.last_token(seq_out, input_ids))
            norm_table = _l2_normalize(self.full_embedding_table())
            logits = keras.ops.matmul(user_emb, keras.ops.transpose(norm_table)) / 0.05
            if self.cand_dist_bias is not None:
                logits = logits + self.cand_dist_bias(input_ids)
            # Mask padding token ID 0 so it can never appear in top-K recommendations
            batch_size = keras.ops.shape(logits)[0]
            pad_col = keras.ops.full((batch_size, 1), -1e9, dtype=logits.dtype)
            return keras.ops.concatenate([pad_col, logits[:, 1:]], axis=1)

        def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
            if training:
                loss = _sampled_softmax_loss(
                    self.embedding_table,
                    y_pred,
                    y,
                    num_sampled,
                    seed=self._seed_generator,
                    embed_fn=self.embed_items if self.meta_encoder is not None else None,
                    vocab_size=vocab_size_with_pad,
                    use_in_batch_negatives=use_in_batch_negatives,
                    item_probs=probs_tensor,
                    anchor_ids=x["input_ids"] if (x is not None and "input_ids" in x) else None,
                    cand_dist_bias=self.cand_dist_bias,
                    geo_neighbors=geo_neighbors_tensor,
                    num_geo_negatives=num_geo_negatives,
                )
            else:
                loss = keras.ops.mean(
                    keras.losses.sparse_categorical_crossentropy(
                        y, y_pred, from_logits=True
                    )
                )
            self._loss_tracker.update_state(loss)
            return loss

        def compute_metrics(self, x, y, y_pred, sample_weight=None):
            """Update NDCG@10 and HR@10 only when ``y_pred`` is 2D full logits (eval mode)."""
            if len(y_pred.shape) == 2 and y_pred.shape[-1] == self._vocab_size + 1:
                self._ndcg_metric.update_state(y, y_pred, sample_weight)
                self._hr_metric.update_state(y, y_pred, sample_weight)
            return {m.name: m.result() for m in self.metrics}

        @property
        def metrics(self):
            return [self._loss_tracker, self._ndcg_metric, self._hr_metric]

    if train_steps is not None and train_steps > 0:
        warmup_steps = max(1, int(0.05 * train_steps))
        lr_schedule: float | keras.optimizers.schedules.LearningRateSchedule = (
            keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=0.0,
                decay_steps=train_steps,
                alpha=0.1,
                warmup_target=learning_rate,
                warmup_steps=warmup_steps,
            )
        )
    else:
        lr_schedule = learning_rate

    model = HSTURecommender()
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=lr_schedule, weight_decay=1e-2
        )
    )
    return model


def main(config_path: str | None = None, data_dir: str | None = None) -> None:
    """CLI entry point for training."""
    if config_path is None or data_dir is None:
        parser = argparse.ArgumentParser(description="Train HSTU recommender")
        parser.add_argument("--config", required=True, help="Path to YAML config")
        parser.add_argument("--data", required=True, help="Directory with TFRecords")
        args = parser.parse_args()
        config_path = args.config
        data_dir = args.data

    import keras
    import numpy as np
    from hstu_rec.dataset import load_config, make_data_factory

    config = load_config(config_path)

    vocab_size_path = Path(data_dir) / "vocab_size.txt"
    if not vocab_size_path.exists():
        raise FileNotFoundError(
            f"vocab_size.txt not found in {data_dir}. Run preprocess first."
        )
    vocab_size = int(vocab_size_path.read_text().strip())

    item_probs = None
    probs_path = Path(data_dir) / "item_probs.npy"
    if config.training.use_in_batch_negatives and probs_path.exists():
        item_probs = np.load(probs_path)

    item_metadata = None
    if config.model.use_item_metadata:
        from hstu_rec.preprocess.metadata import load_item_metadata
        item_metadata = load_item_metadata(data_dir)

    title_embeddings = None
    if config.model.use_title_embeddings:
        from hstu_rec.preprocess.metadata import load_title_embeddings
        title_embeddings = load_title_embeddings(data_dir)

    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
        use_timestamps=config.model.use_timestamps,
        train_steps=config.training.train_steps,
        use_in_batch_negatives=config.training.use_in_batch_negatives,
        item_probs=item_probs,
        item_metadata=item_metadata,
        use_ratings=config.model.use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=config.model.use_spatial_bias,
        use_periodic_time=config.model.use_periodic_time,
        use_candidate_distance_bias=config.model.use_candidate_distance_bias,
        num_geo_negatives=config.training.num_geo_negatives,
    )

    train_ds = make_data_factory(config, data_dir, "train").make()
    val_ds = make_data_factory(config, data_dir, "val").make()

    os.makedirs(config.training.model_dir, exist_ok=True)
    weights_path = os.path.join(config.training.model_dir, "model.weights.h5")

    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=config.training.steps_per_loop,
        epochs=config.training.train_steps // config.training.steps_per_loop,
        validation_steps=config.training.steps_per_eval,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                filepath=weights_path,
                save_best_only=True,
                save_weights_only=True,
                monitor="val_ndcg_at_10",
                mode="max",
            ),
        ],
    )
    print(f"Training complete. Weights saved to {weights_path}")
