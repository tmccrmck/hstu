"""HSTURecommender model assembly and compilation."""
from __future__ import annotations

import math
import os
from pathlib import Path

import keras
import numpy as np

from hstu_rec.encoders import (
    CandidateCategoryBias,
    CompressedItemEmbedding,
    HistoryProfileEncoder,
    ItemMetadataEncoder,
    LastNonPaddingToken,
    LocalNeighborCrossAttention,
    TargetTimeConditioner,
)
from hstu_rec.layers import (
    RelativeBucketedTimeAndPositionBasedBias,
    TimestampHSTU,
)
from hstu_rec.losses import l2_normalize, sampled_softmax_loss
from hstu_rec.metrics import HRAtK, NDCGAtK
from hstu_rec.spatial import (
    CandidateDistanceBias,
    RelativeSpatialDistanceBias,
)
from hstu_rec.static_tables import (
    _TrainableOnlySerializationMixin,
    add_static_table,
    to_replicated_tensor,
)


class HSTURecommender(_TrainableOnlySerializationMixin, keras.Model):
    """Spatio-temporal HSTU recommender with all-position sampled softmax and NDCG@10/HR@10."""

    def __init__(
        self,
        vocab_size: int,
        max_sequence_length: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        num_sampled: int = 10000,
        use_timestamps: bool = False,
        use_in_batch_negatives: bool = False,
        item_probs=None,
        item_metadata: dict | None = None,
        use_ratings: bool = False,
        title_embeddings=None,
        use_spatial_bias: bool = False,
        use_periodic_time: bool = False,
        use_candidate_distance_bias: bool = False,
        use_candidate_category_bias: bool = False,
        use_neighbor_context: bool = False,
        neighbor_context_k: int = 8,
        num_geo_negatives: int = 0,
        geo_loss_weight: float = 0.0,
        semantic_ids=None,
        semantic_codebook_size: int = 256,
        semantic_id_aux_weight: float = 0.0,
        use_gated_fusion: bool = False,
        history_profile: str = "none",
        profile_semantic_ids=None,
        item_embedding_mode: str = "flat",
        item_embedding_dim: int = 32,
        item_hash_buckets: int = 131_072,
        item_embedding_semantic_ids=None,
        use_target_time: bool = False,
        use_rich_metadata: bool = False,
        history_local_time: bool = False,
        target_time_use_delta: bool = True,
        mask_same_user_in_batch: bool = False,
        **kwargs,
    ):
        super().__init__(name="hstu_rec", **kwargs)
        self._vocab_size = vocab_size
        self._vocab_size_with_pad = vocab_size + 1
        self._max_sequence_length = max_sequence_length
        self._model_dim = model_dim
        self._num_sampled = num_sampled
        self._use_in_batch_negatives = use_in_batch_negatives
        self._mask_same_user_in_batch = bool(mask_same_user_in_batch)
        self._num_geo_negatives = num_geo_negatives
        self._geo_loss_weight = float(geo_loss_weight)
        self._semantic_id_aux_weight = float(semantic_id_aux_weight)
        self._item_embedding_mode = item_embedding_mode

        self._probs_tensor = (
            add_static_table(self, "item_probs", item_probs, dtype="float32")
            if item_probs is not None
            else None
        )
        self._geo_neighbors_tensor = (
            add_static_table(self, "geo_neighbors", item_metadata["geo_neighbors"], dtype="int32")
            if (
                item_metadata is not None
                and "geo_neighbors" in item_metadata
                and num_geo_negatives > 0
            )
            else None
        )

        self.meta_encoder = (
            ItemMetadataEncoder(
                item_metadata,
                title_embeddings,
                model_dim,
                semantic_ids=semantic_ids,
                semantic_codebook_size=semantic_codebook_size,
                gated=use_gated_fusion,
                use_rich_metadata=use_rich_metadata,
                name="item_metadata",
            )
            if (
                item_metadata is not None
                or title_embeddings is not None
                or semantic_ids is not None
            )
            else None
        )
        self.sem_heads = None
        if semantic_ids is not None and self._semantic_id_aux_weight > 0.0:
            n_levels = self.meta_encoder._num_sem_levels
            self.sem_heads = []
            for i in range(n_levels):
                head = keras.layers.Dense(
                    int(semantic_codebook_size) + 1, name=f"sem_head_{i}"
                )
                head.build((None, None, model_dim))
                self.sem_heads.append(head)
        self._history_profile_mode = history_profile if history_profile not in (None, "none") else None
        self.history_profile = (
            HistoryProfileEncoder(
                self._history_profile_mode,
                model_dim,
                sem_l1_codes=(
                    None if profile_semantic_ids is None
                    else np.asarray(profile_semantic_ids)[:, 0]
                ),
                codebook_size=semantic_codebook_size,
                name="history_profile",
            )
            if self._history_profile_mode is not None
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
        # Per-visit local solar time for history hour/dow embeddings (15 deg lon = 1 h).
        # Keeps history features consistent with TargetTimeConditioner across US timezones.
        self._hist_lon_offset_sec = None
        if history_local_time and use_periodic_time and has_coords:
            offsets = np.round(np.asarray(item_metadata["longitudes"], dtype=np.float32) * 240.0).astype(np.int32)
            offsets[0] = 0
            self._hist_lon_offset_sec = add_static_table(
                self, "hist_lon_offset_sec", offsets, dtype="int32"
            )
        self.spatial_bias = (
            RelativeSpatialDistanceBias(
                item_metadata["latitudes"],
                item_metadata["longitudes"],
                num_heads=num_heads,
                name="spatial_bias",
            )
            if (use_spatial_bias and has_coords)
            else None
        )
        self.cand_dist_bias = (
            CandidateDistanceBias(
                item_metadata["latitudes"],
                item_metadata["longitudes"],
                model_dim=model_dim,
                name="cand_dist_bias",
            )
            if (use_candidate_distance_bias and has_coords)
            else None
        )
        has_cat_meta = (
            item_metadata is not None
            and "category_ids" in item_metadata
            and "price_buckets" in item_metadata
        )
        self.cand_cat_bias = (
            CandidateCategoryBias(
                item_metadata,
                model_dim=model_dim,
                name="cand_cat_bias",
            )
            if (use_candidate_category_bias and has_cat_meta)
            else None
        )
        self.neighbor_context = (
            LocalNeighborCrossAttention(
                item_metadata,
                model_dim=model_dim,
                k_neighbors=neighbor_context_k,
                semantic_ids=semantic_ids,
                semantic_codebook_size=semantic_codebook_size,
                name="neighbor_context",
            )
            if (
                use_neighbor_context
                and has_coords
                and has_cat_meta
                and "geo_neighbors" in item_metadata
            )
            else None
        )
        self.time_bias = (
            RelativeBucketedTimeAndPositionBasedBias(num_heads=num_heads, name="time_bias")
            if use_timestamps
            else None
        )
        self.target_time = (
            TargetTimeConditioner(
                model_dim=model_dim,
                longitudes=item_metadata["longitudes"] if has_coords else None,
                use_delta=target_time_use_delta,
                name="target_time",
            )
            if use_target_time
            else None
        )

        if item_embedding_mode == "flat":
            item_emb_layer = None
        else:
            emb_sids = (
                item_embedding_semantic_ids
                if item_embedding_semantic_ids is not None
                else semantic_ids
            )
            item_emb_layer = CompressedItemEmbedding(
                mode=item_embedding_mode,
                vocab_size=self._vocab_size_with_pad,
                model_dim=model_dim,
                embed_dim=item_embedding_dim,
                semantic_ids=emb_sids,
                semantic_codebook_size=semantic_codebook_size,
                num_hash_buckets=item_hash_buckets,
                name="item_embedding",
            )

        self.hstu = TimestampHSTU(
            meta_encoder=self.meta_encoder,
            item_embedding_layer=item_emb_layer,
            vocab_size=self._vocab_size_with_pad,
            max_positions=max_sequence_length,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            add_head=False,
            name="hstu",
        )
        self.last_token = LastNonPaddingToken(name="last_token")
        # Learnable softmax temperature (init 0.05, clamped to [0.03, 0.2] in float32)
        self._log_temp = self.add_weight(
            shape=(),
            initializer=keras.initializers.Constant(math.log(0.05)),
            trainable=True,
            dtype="float32",
            name="log_temperature",
        )
        self.item_bias = self.add_weight(
            shape=(self._vocab_size_with_pad,),
            initializer="zeros",
            trainable=True,
            dtype="float32",
            name="item_bias",
        )
        self._seed_generator = keras.random.SeedGenerator()
        self._loss_tracker = keras.metrics.Mean(name="loss")
        self._ndcg_metric = NDCGAtK(k=10)
        self._hr_metric = HRAtK(k=10)
        self._cached_norm_table = None

    def build(self, input_shape) -> None:
        seq_shape = input_shape["input_ids"] if isinstance(input_shape, dict) else input_shape
        if self.meta_encoder is not None and not self.meta_encoder.built:
            self.meta_encoder.build(seq_shape)
        if self.rating_embedding is not None and not self.rating_embedding.built:
            self.rating_embedding.build(seq_shape)
        if self.hour_embedding is not None and not self.hour_embedding.built:
            self.hour_embedding.build(seq_shape)
        if self.dow_embedding is not None and not self.dow_embedding.built:
            self.dow_embedding.build(seq_shape)
        if self.time_bias is not None and not self.time_bias.built:
            self.time_bias.build(seq_shape)
        if self.spatial_bias is not None and not self.spatial_bias.built:
            self.spatial_bias.build(seq_shape)
        if not self.hstu.built:
            self.hstu.build(seq_shape)
        if self.neighbor_context is not None and not self.neighbor_context.built:
            self.neighbor_context.build((*seq_shape, self._model_dim))
        if self.target_time is not None and not self.target_time.built:
            self.target_time.build((*seq_shape, self._model_dim))
        super().build(input_shape)

    def ensure_built(self) -> None:
        """Create every weight eagerly with a tiny ``training=True`` call (no full-catalogue work).

        Some sublayers create weights lazily on first call, so ``build()`` alone isn't enough,
        and that first call must not happen inside a ``jax.jit`` trace.
        """
        if getattr(self, "_eager_built", False):
            return
        L = self._max_sequence_length
        # Under a distribution, the batch dim must divide evenly across devices.
        bs = len(keras.distribution.list_devices()) if keras.distribution.distribution() is not None else 1
        dummy = {"input_ids": np.zeros((bs, L), dtype=np.int32)}
        if self.time_bias is not None or self.hour_embedding is not None or self.target_time is not None:
            dummy["timestamps"] = np.zeros((bs, L), dtype=np.int32)
        if self.target_time is not None:
            dummy["target_timestamps"] = np.zeros((bs, L), dtype=np.int32)
        if self.rating_embedding is not None:
            dummy["ratings"] = np.zeros((bs, L), dtype=np.int32)
        if self.history_profile is not None:
            dummy["old_ids"] = np.zeros((bs, 1), dtype=np.int32)
        self(dummy, training=True)
        self._eager_built = True

    def cache_eval_table(self) -> None:
        """Precompute and cache L2-normalized full item embeddings for fast static eval."""
        self.ensure_built()
        self._cached_norm_table = to_replicated_tensor(
            l2_normalize(self.full_embedding_table()), dtype=self.compute_dtype
        )

    def clear_eval_table(self) -> None:
        """Release cached eval embedding table."""
        self._cached_norm_table = None

    @property
    def temperature(self):
        return keras.ops.clip(keras.ops.exp(self._log_temp), 0.03, 0.2)

    @property
    def embedding_table(self):
        if hasattr(self.hstu.item_embedding, "full_table"):
            return self.hstu.item_embedding.full_table()
        return self.hstu.item_embedding.embeddings

    def base_embedding_chunk(self, start: int, end: int):
        """Return ``(end - start, model_dim)`` base item embeddings without full-vocab intermediates."""
        if hasattr(self.hstu.item_embedding, "chunk"):
            return self.hstu.item_embedding.chunk(start, end)
        return self.hstu.item_embedding.embeddings[start:end]

    def embed_items(self, item_ids):
        emb = self.hstu.item_embedding(item_ids)
        if self.meta_encoder is not None:
            emb = self.meta_encoder.fused(item_ids, emb)
        return emb

    def full_embedding_table(self, chunk_size: int = 262_144):
        if not hasattr(self.hstu.item_embedding, "chunk"):
            table = self.hstu.item_embedding.embeddings
            if self.meta_encoder is not None:
                table = self.meta_encoder.full_fused_table(table, chunk_size=chunk_size)
            return table
        n = self._vocab_size_with_pad
        if n <= chunk_size:
            base = self.base_embedding_chunk(0, n)
            return self.meta_encoder.fused_chunk(0, n, base) if self.meta_encoder is not None else base
        chunks = []
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            base = self.base_embedding_chunk(s, e)
            chunks.append(
                self.meta_encoder.fused_chunk(s, e, base) if self.meta_encoder is not None else base
            )
        return keras.ops.concatenate(chunks, axis=0)

    def encode_sequence(self, inputs, training=False):
        input_ids = inputs["input_ids"]
        padding_mask = keras.ops.cast(input_ids, "bool")

        attention_bias = None
        if self.time_bias is not None:
            timestamps = keras.ops.cast(inputs["timestamps"], "int32")
            attention_bias = keras.ops.cast(self.time_bias(timestamps), "float32")
        if self.spatial_bias is not None:
            sp_bias = self.spatial_bias(input_ids)
            attention_bias = sp_bias if attention_bias is None else attention_bias + sp_bias

        action_embeddings = None
        mask_c = keras.ops.cast(keras.ops.expand_dims(padding_mask, -1), self.compute_dtype)
        if self.rating_embedding is not None:
            ratings = keras.ops.cast(inputs["ratings"], "int32")
            action_embeddings = self.rating_embedding(ratings) * mask_c
        if self.hour_embedding is not None:
            ts = keras.ops.cast(inputs["timestamps"], "int32")
            if self._hist_lon_offset_sec is not None:
                ts = ts + keras.ops.take(self._hist_lon_offset_sec, input_ids, axis=0)
            hours = keras.ops.mod(keras.ops.floor_divide(ts, 3600), 24)
            dows = keras.ops.mod(keras.ops.floor_divide(ts, 86400) + 4, 7)
            periodic = (self.hour_embedding(hours) + self.dow_embedding(dows)) * mask_c
            action_embeddings = (
                periodic if action_embeddings is None else action_embeddings + periodic
            )
        if self.history_profile is not None and "old_ids" in inputs:
            old_ids = keras.ops.cast(inputs["old_ids"], "int32")
            item_emb = self.embed_items(old_ids) if self._history_profile_mode == "embedding" else None
            prof = keras.ops.cast(self.history_profile(old_ids, item_emb=item_emb), self.compute_dtype)
            prof = keras.ops.expand_dims(prof, 1) * mask_c  # broadcast to every real position
            action_embeddings = prof if action_embeddings is None else action_embeddings + prof

        seq_out = self.hstu(
            input_ids,
            padding_mask=padding_mask,
            attention_bias=attention_bias,
            action_embeddings=action_embeddings,
            training=training,
        )
        if self.neighbor_context is not None:
            seq_out = self.neighbor_context(seq_out, input_ids)
        return seq_out

    def encode_user(self, inputs, training=False):
        seq_out = self.encode_sequence(inputs, training=training)
        last_h = self.last_token(seq_out, inputs["input_ids"])
        if self.target_time is not None and "target_timestamps" in inputs and "timestamps" in inputs:
            input_ids = inputs["input_ids"]
            mask = keras.ops.not_equal(input_ids, 0)
            seq_len = keras.ops.shape(input_ids)[1]
            pos = keras.ops.arange(seq_len, dtype="int32")
            last_idx = keras.ops.argmax(
                keras.ops.where(mask, pos, keras.ops.full_like(pos, -1)), axis=1
            )
            gather_idx = keras.ops.expand_dims(last_idx, axis=-1)
            last_id = keras.ops.squeeze(keras.ops.take_along_axis(input_ids, gather_idx, axis=1), axis=1)
            last_ts = keras.ops.squeeze(
                keras.ops.take_along_axis(keras.ops.cast(inputs["timestamps"], "int32"), gather_idx, axis=1),
                axis=1,
            )
            tgt_ts = inputs["target_timestamps"]
            if len(tgt_ts.shape) == 2:
                tgt_ts = keras.ops.squeeze(keras.ops.take_along_axis(tgt_ts, gather_idx, axis=1), axis=1)
            last_h = self.target_time(last_h, tgt_ts, last_ts, last_id)
        return l2_normalize(last_h)

    def score_with_table(self, inputs, norm_table, user_emb=None):
        if user_emb is None:
            user_emb = self.encode_user(inputs, training=False)
        u = keras.ops.cast(user_emb, norm_table.dtype)
        logits = (
            keras.ops.cast(keras.ops.matmul(u, keras.ops.transpose(norm_table)), "float32")
            / self.temperature
            + keras.ops.expand_dims(self.item_bias, axis=0)
        )
        if self.cand_cat_bias is not None:
            logits = logits + keras.ops.cast(self.cand_cat_bias(user_emb), "float32")
        if self.cand_dist_bias is not None:
            logits = logits + keras.ops.cast(
                self.cand_dist_bias(inputs["input_ids"], user_emb=user_emb), "float32"
            )
        batch_size = keras.ops.shape(logits)[0]
        pad_col = keras.ops.full((batch_size, 1), -1e9, dtype="float32")
        return keras.ops.concatenate([pad_col, logits[:, 1:]], axis=1)

    def call(self, inputs, training=False):
        if training:
            seq_out = self.encode_sequence(inputs, training=True)
            if self.target_time is not None and "target_timestamps" in inputs and "timestamps" in inputs:
                seq_out = self.target_time(
                    seq_out, inputs["target_timestamps"], inputs["timestamps"], inputs["input_ids"]
                )
            return l2_normalize(seq_out)

        user_emb = self.encode_user(inputs, training=False)
        norm_table = (
            self._cached_norm_table
            if self._cached_norm_table is not None
            else keras.ops.cast(l2_normalize(self.full_embedding_table()), self.compute_dtype)
        )
        return self.score_with_table(inputs, norm_table, user_emb=user_emb)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        if training:
            use_embed_fn = self.meta_encoder is not None or self._item_embedding_mode != "flat"
            loss = sampled_softmax_loss(
                None if use_embed_fn else self.embedding_table,
                y_pred,
                y,
                self._num_sampled,
                seed=self._seed_generator,
                temperature=self.temperature,
                embed_fn=self.embed_items if use_embed_fn else None,
                vocab_size=self._vocab_size_with_pad,
                use_in_batch_negatives=self._use_in_batch_negatives,
                item_probs=self._probs_tensor,
                anchor_ids=x["input_ids"] if (x is not None and "input_ids" in x) else None,
                cand_dist_bias=self.cand_dist_bias,
                cand_cat_bias=self.cand_cat_bias,
                geo_neighbors=self._geo_neighbors_tensor,
                num_geo_negatives=self._num_geo_negatives,
                geo_loss_weight=self._geo_loss_weight,
                item_bias=self.item_bias,
                mask_same_user_in_batch=self._mask_same_user_in_batch,
            )
            if self.sem_heads is not None and self.meta_encoder is not None:
                # Auxiliary next-code cross-entropy over target POI's (c_1, ..., c_L)
                target_codes = keras.ops.take(
                    self.meta_encoder._sem_ids, keras.ops.cast(y, "int32"), axis=0
                )  # (B, L_seq, num_levels)
                valid_mask = keras.ops.cast(keras.ops.not_equal(y, 0), "float32")
                denom = keras.ops.maximum(keras.ops.sum(valid_mask), 1.0)
                aux_loss = 0.0
                for lvl, head in enumerate(self.sem_heads):
                    c_logits = keras.ops.cast(head(y_pred), "float32")
                    c_targets = target_codes[..., lvl]
                    ce = keras.losses.sparse_categorical_crossentropy(
                        c_targets, c_logits, from_logits=True
                    )
                    aux_loss = aux_loss + keras.ops.sum(ce * valid_mask) / denom
                loss = loss + (
                    self._semantic_id_aux_weight / float(len(self.sem_heads))
                ) * aux_loss
        else:
            loss = keras.ops.mean(
                keras.losses.sparse_categorical_crossentropy(y, y_pred, from_logits=True)
            )
        self._loss_tracker.update_state(loss)
        return loss

    def compute_metrics(self, x, y, y_pred, sample_weight=None):
        if len(y_pred.shape) == 2 and y_pred.shape[-1] == self._vocab_size_with_pad:
            self._ndcg_metric.update_state(y, y_pred, sample_weight)
            self._hr_metric.update_state(y, y_pred, sample_weight)
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [self._loss_tracker, self._ndcg_metric, self._hr_metric]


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
    use_candidate_category_bias: bool = False,
    use_neighbor_context: bool = False,
    neighbor_context_k: int = 8,
    num_geo_negatives: int = 0,
    geo_loss_weight: float = 0.0,
    steps_per_execution: int = 1,
    semantic_ids=None,
    semantic_codebook_size: int = 256,
    semantic_id_aux_weight: float = 0.0,
    use_gated_fusion: bool = False,
    history_profile: str = "none",
    profile_semantic_ids=None,
    item_embedding_mode: str = "flat",
    item_embedding_dim: int = 32,
    item_hash_buckets: int = 131_072,
    item_embedding_semantic_ids=None,
    use_target_time: bool = False,
    use_rich_metadata: bool = False,
    exclude_emb_weight_decay: bool = False,
    history_local_time: bool = False,
    target_time_use_delta: bool = True,
    mask_same_user_in_batch: bool = False,
) -> HSTURecommender:
    """Build and compile an :class:`HSTURecommender` with AdamW + optional CosineDecay."""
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

    model = HSTURecommender(
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
        model_dim=model_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        num_sampled=num_sampled,
        use_timestamps=use_timestamps,
        use_in_batch_negatives=use_in_batch_negatives,
        item_probs=item_probs,
        item_metadata=item_metadata,
        use_ratings=use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=use_spatial_bias,
        use_periodic_time=use_periodic_time,
        use_candidate_distance_bias=use_candidate_distance_bias,
        use_candidate_category_bias=use_candidate_category_bias,
        use_neighbor_context=use_neighbor_context,
        neighbor_context_k=neighbor_context_k,
        num_geo_negatives=num_geo_negatives,
        geo_loss_weight=geo_loss_weight,
        semantic_ids=semantic_ids,
        semantic_codebook_size=semantic_codebook_size,
        semantic_id_aux_weight=semantic_id_aux_weight,
        use_gated_fusion=use_gated_fusion,
        history_profile=history_profile,
        profile_semantic_ids=profile_semantic_ids,
        item_embedding_mode=item_embedding_mode,
        item_embedding_dim=item_embedding_dim,
        item_hash_buckets=item_hash_buckets,
        item_embedding_semantic_ids=item_embedding_semantic_ids,
        use_target_time=use_target_time,
        use_rich_metadata=use_rich_metadata,
        history_local_time=history_local_time,
        target_time_use_delta=target_time_use_delta,
        mask_same_user_in_batch=mask_same_user_in_batch,
    )
    optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-2)
    if exclude_emb_weight_decay:
        optimizer.exclude_from_weight_decay(var_names=["emb", "bias", "log_temperature"])
    model.compile(
        optimizer=optimizer,
        steps_per_execution=steps_per_execution,
    )
    return model


def build_model_from_config(
    config,
    data_dir: str | Path,
    *,
    for_eval: bool = False,
    weights_path: str | Path | None = None,
) -> HSTURecommender:
    """Load data side-tables and build an :class:`HSTURecommender` from a parsed :class:`Config`.

    Centralizes metadata, MiniLM title embeddings, Semantic IDs, and optional checkpoint
    loading so ``train.py``, ``evaluate.py``, and ``recommend.py`` never drift on model flags.
    """
    data = Path(data_dir)
    vocab_size_path = data / "vocab_size.txt"
    if not vocab_size_path.exists():
        raise FileNotFoundError(
            f"vocab_size.txt not found in {data_dir}. Run preprocess first."
        )
    vocab_size = int(vocab_size_path.read_text().strip())

    item_probs = None
    if not for_eval and config.training.use_in_batch_negatives:
        probs_path = data / "item_probs.npy"
        if probs_path.exists():
            item_probs = np.load(probs_path)
        else:
            print(
                f"WARNING: use_in_batch_negatives=True but {probs_path} not found; "
                "log-Q popularity correction disabled."
            )

    item_metadata = None
    if config.model.use_item_metadata:
        from hstu_rec.preprocess.metadata import load_item_metadata
        item_metadata = load_item_metadata(data_dir)

    title_embeddings = None
    if config.model.use_title_embeddings:
        from hstu_rec.preprocess.metadata import load_title_embeddings
        title_embeddings = load_title_embeddings(data_dir, as_float16=True)

    sid_arr = None
    needs_sids = (
        config.model.use_semantic_ids
        or config.model.history_profile == "sid"
        or config.model.item_embedding_mode == "sid_hybrid"
    )
    if needs_sids:
        from hstu_rec.preprocess.semantic_ids import (
            load_or_build_semantic_ids,
            load_semantic_ids,
            write_semantic_ids,
        )
        if weights_path is not None:
            sid_arr = load_semantic_ids(Path(weights_path).parent, vocab_size=vocab_size)
        if sid_arr is None:
            sid_arr = load_or_build_semantic_ids(
                data_dir=data_dir,
                item_metadata=item_metadata,
                title_embeddings=title_embeddings,
                num_levels=config.model.semantic_id_levels,
                codebook_size=config.model.semantic_id_codebook_size,
                vocab_size=vocab_size,
            )
        if not for_eval:
            os.makedirs(config.training.model_dir, exist_ok=True)
            write_semantic_ids(config.training.model_dir, sid_arr)

    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=0.0 if for_eval else config.model.dropout,
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
        use_timestamps=config.model.use_timestamps,
        train_steps=None if for_eval else config.training.train_steps,
        use_in_batch_negatives=False if for_eval else config.training.use_in_batch_negatives,
        item_probs=item_probs,
        item_metadata=item_metadata,
        use_ratings=config.model.use_ratings,
        title_embeddings=title_embeddings,
        use_spatial_bias=config.model.use_spatial_bias,
        use_periodic_time=config.model.use_periodic_time,
        use_candidate_distance_bias=config.model.use_candidate_distance_bias,
        use_candidate_category_bias=config.model.use_candidate_category_bias,
        use_neighbor_context=config.model.use_neighbor_context,
        neighbor_context_k=config.model.neighbor_context_k,
        num_geo_negatives=0 if for_eval else config.training.num_geo_negatives,
        geo_loss_weight=0.0 if for_eval else config.training.geo_loss_weight,
        steps_per_execution=1 if for_eval else config.training.steps_per_execution,
        semantic_ids=sid_arr if config.model.use_semantic_ids else None,
        semantic_codebook_size=config.model.semantic_id_codebook_size,
        semantic_id_aux_weight=config.model.semantic_id_aux_weight,
        use_gated_fusion=config.model.use_gated_fusion,
        history_profile=config.model.history_profile,
        profile_semantic_ids=sid_arr if config.model.history_profile == "sid" else None,
        item_embedding_mode=config.model.item_embedding_mode,
        item_embedding_dim=config.model.item_embedding_dim,
        item_hash_buckets=config.model.item_hash_buckets,
        item_embedding_semantic_ids=sid_arr if config.model.item_embedding_mode == "sid_hybrid" else None,
        use_target_time=config.model.use_target_time,
        use_rich_metadata=config.model.use_rich_metadata,
        exclude_emb_weight_decay=config.model.exclude_emb_weight_decay,
        history_local_time=config.model.history_local_time,
        target_time_use_delta=config.model.target_time_use_delta,
        mask_same_user_in_batch=False if for_eval else config.training.mask_same_user_in_batch,
    )

    if weights_path is not None:
        model.ensure_built()
        model.load_weights(weights_path)
    return model
