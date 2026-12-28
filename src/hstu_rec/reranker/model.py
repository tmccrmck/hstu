"""Stage-2 Cross-Attention + Listwise Set Transformer Reranker (Keras 3 + JAX)."""
from __future__ import annotations

import keras
import numpy as np

from hstu_rec.metrics import HRAtK, NDCGAtK
from hstu_rec.reranker.features import (
    DIST_NUM_BUCKETS,
    NUM_CROSS_FEATURES,
    NUM_STAGE1_SCORES,
    RerankerFeatureExtractor,
)
from hstu_rec.static_tables import _TrainableOnlySerializationMixin, add_static_table


class _OneHotBias(keras.layers.Layer):
    """Small discrete bucket -> per-head bias via dense matmul (avoids GPU scatter-add contention)."""

    def __init__(self, num_buckets: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        self._num_buckets = int(num_buckets)
        self._num_heads = int(num_heads)
        self.proj = keras.layers.Dense(
            self._num_heads,
            use_bias=False,
            kernel_initializer="zeros",
            name="bias_proj",
        )

    def call(self, idx):
        oh = keras.ops.one_hot(
            keras.ops.cast(idx, "int32"), self._num_buckets, dtype=self.compute_dtype
        )
        return keras.ops.cast(self.proj(oh), "float32")


class _BiasedAttentionBlock(keras.layers.Layer):
    """Pre-LN Multi-Head Attention (cross or self) with additive per-head pairwise biases + SiLU FFN."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.15, **kwargs):
        super().__init__(**kwargs)
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})")
        self._dim = int(model_dim)
        self._heads = int(num_heads)
        self._head_dim = self._dim // self._heads
        self._scale = float(self._head_dim) ** -0.5

        self.q_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="q_norm")
        self.kv_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="kv_norm")
        self.q_proj = keras.layers.Dense(self._dim, use_bias=False, name="q_proj")
        self.k_proj = keras.layers.Dense(self._dim, use_bias=False, name="k_proj")
        self.v_proj = keras.layers.Dense(self._dim, use_bias=False, name="v_proj")
        self.out_proj = keras.layers.Dense(self._dim, use_bias=False, name="out_proj")
        self.attn_drop = keras.layers.Dropout(dropout, name="attn_drop")

        self.ffn_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="ffn_norm")
        self.ffn_up = keras.layers.Dense(self._dim * 2, activation="silu", name="ffn_up")
        self.ffn_drop = keras.layers.Dropout(dropout, name="ffn_drop")
        self.ffn_down = keras.layers.Dense(self._dim, name="ffn_down")

    def call(self, q_in, kv_in, key_mask, pair_bias=None, training: bool = False):
        """Run Pre-LN attention: ``q_in (B, Q, D)``, ``kv_in (B, M, D)``, ``key_mask (B, M)`` bool."""
        qn = self.q_norm(q_in)
        kvn = self.kv_norm(kv_in)
        b = keras.ops.shape(qn)[0]
        q_len = keras.ops.shape(qn)[1]
        m_len = keras.ops.shape(kvn)[1]

        q = keras.ops.transpose(
            keras.ops.reshape(self.q_proj(qn), (b, q_len, self._heads, self._head_dim)),
            (0, 2, 1, 3),
        )  # (B, H, Q, Dh)
        k = keras.ops.transpose(
            keras.ops.reshape(self.k_proj(kvn), (b, m_len, self._heads, self._head_dim)),
            (0, 2, 1, 3),
        )  # (B, H, M, Dh)
        v = keras.ops.transpose(
            keras.ops.reshape(self.v_proj(kvn), (b, m_len, self._heads, self._head_dim)),
            (0, 2, 1, 3),
        )  # (B, H, M, Dh)

        scores = keras.ops.matmul(
            keras.ops.cast(q, "float32"),
            keras.ops.transpose(keras.ops.cast(k, "float32"), (0, 1, 3, 2)),
        ) * self._scale  # (B, H, Q, M)
        if pair_bias is not None:
            scores = scores + keras.ops.cast(pair_bias, "float32")

        km = keras.ops.expand_dims(keras.ops.expand_dims(key_mask, axis=1), axis=1)  # (B, 1, 1, M)
        scores = keras.ops.where(km, scores, keras.ops.full_like(scores, -1e9))
        weights = keras.ops.softmax(scores, axis=-1)
        any_key = keras.ops.any(km, axis=-1, keepdims=True)
        weights = keras.ops.where(any_key, weights, keras.ops.zeros_like(weights))
        weights = keras.ops.cast(weights, v.dtype)
        weights = self.attn_drop(weights, training=training)

        ctx = keras.ops.matmul(weights, v)  # (B, H, Q, Dh)
        ctx = keras.ops.reshape(keras.ops.transpose(ctx, (0, 2, 1, 3)), (b, q_len, self._dim))
        x = q_in + self.attn_drop(self.out_proj(ctx), training=training)

        ffn = self.ffn_down(self.ffn_drop(self.ffn_up(self.ffn_norm(x)), training=training))
        return x + self.ffn_drop(ffn, training=training)


class HSTUStage2Reranker(_TrainableOnlySerializationMixin, keras.Model):
    """Cross-Attention + Listwise Set Transformer Reranker over Stage-1 Top-K candidates.

    At initialization, ``stage1_alpha = 1.0`` and ``score_head`` is zero-initialized, so
    Step-0 predictions reproduce Stage-1's exact ranking (guaranteed monotonic uphill start).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        item_metadata: dict,
        stage1_norm_table=None,
        title_embeddings=None,
        semantic_ids=None,
        semantic_codebook_size: int = 256,
        model_dim: int = 128,
        num_heads: int = 4,
        num_cross_layers: int = 2,
        num_listwise_layers: int = 2,
        dropout: float = 0.15,
        stage1_score_dropout: float = 0.15,
        use_cross_attn: bool = True,
        use_listwise_attn: bool = True,
        **kwargs,
    ):
        super().__init__(name="hstu_stage2_reranker", **kwargs)
        self._vocab_size = int(vocab_size)
        self._vocab_size_with_pad = self._vocab_size + 1
        self._model_dim = int(model_dim)
        self._num_heads = int(num_heads)
        self._stage1_score_dropout = float(stage1_score_dropout)
        self._use_cross_attn = bool(use_cross_attn) and num_cross_layers > 0
        self._use_listwise_attn = bool(use_listwise_attn) and num_listwise_layers > 0

        self.feature_extractor = RerankerFeatureExtractor(
            item_metadata, vocab_size=self._vocab_size, name="feature_extractor"
        )

        table_dtype = (
            "bfloat16"
            if keras.mixed_precision.global_policy().compute_dtype == "bfloat16"
            else "float16"
        )

        # Static frozen lookup tables (excluded from .weights.h5!)
        n = self._vocab_size_with_pad
        if "multi_category_ids" in item_metadata:
            mcat = np.asarray(item_metadata["multi_category_ids"], dtype=np.int32)
        else:
            mcat = np.zeros((n, 3), dtype=np.int32)
            mcat[:, 0] = np.asarray(item_metadata.get("category_ids", np.zeros(n, dtype=np.int32)), dtype=np.int32)
        self._multi_cat = add_static_table(self, "m_multi_cat", mcat, dtype="int32")
        self._price = add_static_table(
            self,
            "m_price",
            np.asarray(item_metadata.get("price_buckets", np.zeros(n, dtype=np.int32)), dtype=np.int32),
            dtype="int32",
        )
        num_cats = int(item_metadata.get("num_categories", int(mcat.max()) + 1))
        num_price = int(item_metadata.get("num_price_buckets", 8))

        self.cat_emb = keras.layers.Embedding(max(num_cats, 2), 32, name="rr_cat_emb")
        self.price_emb = keras.layers.Embedding(max(num_price, 2), 8, name="rr_price_emb")

        self._has_s1_emb = stage1_norm_table is not None
        if self._has_s1_emb:
            self._s1_table = add_static_table(
                self, "s1_norm_table", np.asarray(stage1_norm_table), dtype=table_dtype
            )
            self.s1_emb_proj = keras.layers.Dense(64, use_bias=False, name="s1_emb_proj")

        self._has_titles = title_embeddings is not None
        if self._has_titles:
            self._title_embs = add_static_table(
                self, "rr_title_embs", np.asarray(title_embeddings), dtype=table_dtype
            )
            self.title_proj = keras.layers.Dense(48, use_bias=False, name="rr_title_proj")

        self._has_sem = semantic_ids is not None
        if self._has_sem:
            sem_arr = np.asarray(semantic_ids, dtype=np.int32)
            self._num_sem_levels = int(sem_arr.shape[1])
            self._sem_ids = add_static_table(self, "rr_sem_ids", sem_arr, dtype="int32")
            self.sem_embs = [
                keras.layers.Embedding(int(semantic_codebook_size) + 1, 12, name=f"rr_sem_emb_{i}")
                for i in range(self._num_sem_levels)
            ]

        # Shared temporal embeddings
        self.hour_emb = keras.layers.Embedding(24, 12, name="rr_hour_emb")
        self.dow_emb = keras.layers.Embedding(7, 8, name="rr_dow_emb")
        self.delta_emb = keras.layers.Embedding(129, 12, name="rr_delta_emb")

        # Candidate encoder MLP
        self.cross_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="cross_norm")
        self.cand_in_proj = keras.layers.Dense(self._model_dim, activation="silu", name="cand_in_proj")
        self.cand_in_drop = keras.layers.Dropout(dropout, name="cand_in_drop")
        self.cand_in_proj2 = keras.layers.Dense(self._model_dim, name="cand_in_proj2")

        # Candidate -> History Cross-Attention
        if self._use_cross_attn:
            self.rating_emb = keras.layers.Embedding(6, 8, name="rr_rating_emb")
            self.hist_in_proj = keras.layers.Dense(self._model_dim, activation="silu", name="hist_in_proj")
            self.ch_dist_bias = _OneHotBias(DIST_NUM_BUCKETS + 1, self._num_heads, name="ch_dist_bias")
            self.ch_cat_bias = _OneHotBias(3, self._num_heads, name="ch_cat_bias")
            self.ch_hour_bias = _OneHotBias(14, self._num_heads, name="ch_hour_bias")
            self.ch_sim_bias = keras.layers.Dense(
                self._num_heads, use_bias=False, kernel_initializer="zeros", name="ch_sim_bias"
            )
            self.cross_blocks = [
                _BiasedAttentionBlock(self._model_dim, self._num_heads, dropout=dropout, name=f"cross_block_{i}")
                for i in range(num_cross_layers)
            ]

        # Listwise Candidate <-> Candidate Self-Attention
        if self._use_listwise_attn:
            self.cc_dist_bias = _OneHotBias(DIST_NUM_BUCKETS + 1, self._num_heads, name="cc_dist_bias")
            self.cc_cat_bias = _OneHotBias(2, self._num_heads, name="cc_cat_bias")
            self.cc_sim_bias = keras.layers.Dense(
                self._num_heads, use_bias=False, kernel_initializer="zeros", name="cc_sim_bias"
            )
            self.listwise_blocks = [
                _BiasedAttentionBlock(self._model_dim, self._num_heads, dropout=dropout, name=f"listwise_block_{i}")
                for i in range(num_listwise_layers)
            ]

        # Zero-init residual scoring head over Stage-1 total logit
        self.final_norm = keras.layers.LayerNormalization(epsilon=1e-5, name="final_norm")
        self.score_head = keras.layers.Dense(
            1,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            dtype="float32",
            name="score_head",
        )
        self.stage1_alpha = self.add_weight(
            shape=(),
            initializer="ones",
            trainable=True,
            dtype="float32",
            name="stage1_alpha",
        )

        self._seed_generator = keras.random.SeedGenerator()
        self._loss_tracker = keras.metrics.Mean(name="loss")
        self._hr_metric = HRAtK(k=10)
        self._ndcg_metric = NDCGAtK(k=10)

    def _pool_multi_cat(self, ids):
        mc = keras.ops.take(self._multi_cat, ids, axis=0)  # (..., 3)
        emb = self.cat_emb(mc)                             # (..., 3, 32)
        valid = keras.ops.cast(keras.ops.not_equal(mc, 0), emb.dtype)
        denom = keras.ops.maximum(keras.ops.sum(valid, axis=-1, keepdims=True), 1.0)
        return keras.ops.sum(emb * keras.ops.expand_dims(valid, axis=-1), axis=-2) / denom

    def _item_content_parts(self, ids, *, s1_vec=None, title_vec=None) -> list:
        parts = [
            self._pool_multi_cat(ids),
            self.price_emb(keras.ops.take(self._price, ids, axis=0)),
        ]
        if self._has_s1_emb:
            sv = s1_vec if s1_vec is not None else keras.ops.take(self._s1_table, ids, axis=0)
            parts.append(self.s1_emb_proj(keras.ops.cast(sv, self.compute_dtype)))
        if self._has_titles:
            tv = title_vec if title_vec is not None else keras.ops.take(self._title_embs, ids, axis=0)
            parts.append(self.title_proj(keras.ops.cast(tv, self.compute_dtype)))
        if self._has_sem:
            codes = keras.ops.take(self._sem_ids, ids, axis=0)
            for lvl, emb in enumerate(self.sem_embs):
                parts.append(emb(codes[..., lvl]))
        return parts

    def call(self, inputs, training: bool = False):
        cand_ids = keras.ops.cast(inputs["cand_ids"], "int32")          # (B, K)
        s1_scores = keras.ops.cast(inputs["stage1_scores"], "float32")  # (B, K, 5)
        input_ids = keras.ops.cast(inputs["input_ids"], "int32")        # (B, L)
        timestamps = keras.ops.cast(inputs["timestamps"], "int32")      # (B, L)
        ratings = keras.ops.cast(inputs["ratings"], "int32")            # (B, L)
        target_ts = keras.ops.cast(inputs["target_timestamps"], "int32")  # (B,)
        old_ids = inputs.get("old_ids")

        s1_mask = None
        if training and self._stage1_score_dropout > 0.0:
            keep = keras.ops.greater_equal(
                keras.random.uniform(
                    shape=(keras.ops.shape(cand_ids)[0], 1, 1),
                    dtype="float32",
                    seed=self._seed_generator,
                ),
                self._stage1_score_dropout,
            )
            s1_mask = keras.ops.cast(keep, "float32") / (1.0 - self._stage1_score_dropout)

        # Gather frozen Stage-1 & MiniLM vectors ONCE and share across similarity features + token encoders
        cand_s1 = hist_s1 = old_s1 = None
        if self._has_s1_emb:
            cand_s1 = keras.ops.cast(keras.ops.take(self._s1_table, cand_ids, axis=0), self.compute_dtype)
            hist_s1 = keras.ops.cast(keras.ops.take(self._s1_table, input_ids, axis=0), self.compute_dtype)
            if old_ids is not None:
                old_s1 = keras.ops.cast(
                    keras.ops.take(self._s1_table, keras.ops.cast(old_ids, "int32"), axis=0),
                    self.compute_dtype,
                )
        cand_title = hist_title = None
        if self._has_titles:
            cand_title = keras.ops.cast(keras.ops.take(self._title_embs, cand_ids, axis=0), self.compute_dtype)
            hist_title = keras.ops.cast(keras.ops.take(self._title_embs, input_ids, axis=0), self.compute_dtype)

        feats = self.feature_extractor(
            cand_ids=cand_ids,
            stage1_scores=s1_scores,
            input_ids=input_ids,
            timestamps=timestamps,
            ratings=ratings,
            target_timestamps=target_ts,
            old_ids=old_ids,
            stage1_score_mask=s1_mask,
            cand_s1_emb=cand_s1,
            hist_s1_emb=hist_s1,
            old_s1_emb=old_s1,
            cand_title_emb=cand_title,
            hist_title_emb=hist_title,
        )

        # ---- Candidate tokens (B, K, d) ----
        k_len = keras.ops.shape(cand_ids)[1]
        tgt_time_vec = keras.ops.concatenate(
            [
                self.hour_emb(feats["tgt_hour"]),
                self.dow_emb(feats["tgt_dow"]),
                self.delta_emb(feats["tgt_delta_b"]),
            ],
            axis=-1,
        )  # (B, 32)
        tgt_time_k = keras.ops.broadcast_to(
            keras.ops.expand_dims(tgt_time_vec, axis=1),
            (keras.ops.shape(cand_ids)[0], k_len, keras.ops.shape(tgt_time_vec)[-1]),
        )
        cross_n = keras.ops.cast(self.cross_norm(feats["cross_feats"]), self.compute_dtype)
        cand_parts = [cross_n, keras.ops.cast(tgt_time_k, self.compute_dtype)] + self._item_content_parts(
            cand_ids, s1_vec=cand_s1, title_vec=cand_title
        )
        c = self.cand_in_proj(keras.ops.concatenate(cand_parts, axis=-1))
        c = self.cand_in_proj2(self.cand_in_drop(c, training=training))

        cand_valid = keras.ops.not_equal(cand_ids, 0)
        hist_valid = keras.ops.not_equal(input_ids, 0)

        # ---- Candidate -> History Cross-Attention ----
        if self._use_cross_attn:
            hist_parts = self._item_content_parts(input_ids, s1_vec=hist_s1, title_vec=hist_title) + [
                self.rating_emb(ratings),
                self.hour_emb(feats["hist_hour"]),
                self.dow_emb(feats["hist_dow"]),
                self.delta_emb(feats["hist_age_b"]),
            ]
            h = self.hist_in_proj(keras.ops.concatenate(hist_parts, axis=-1))
            h = h * keras.ops.expand_dims(keras.ops.cast(hist_valid, h.dtype), axis=-1)

            ch_sim_pair = keras.ops.cast(
                keras.ops.stack([feats["ch_s1_sim"], feats["ch_title_sim"]], axis=-1),
                self.compute_dtype,
            )
            ch_bias = (
                self.ch_dist_bias(feats["cand_hist_dist_buckets"])
                + self.ch_cat_bias(feats["cand_hist_cat_match"])
                + self.ch_hour_bias(feats["cand_hist_hour_diff"])
                + keras.ops.cast(self.ch_sim_bias(ch_sim_pair), "float32")
            )  # (B, K, L, H)
            ch_bias = keras.ops.transpose(ch_bias, (0, 3, 1, 2))  # (B, H, K, L)
            for block in self.cross_blocks:
                c = block(c, h, key_mask=hist_valid, pair_bias=ch_bias, training=training)

        # ---- Listwise Candidate <-> Candidate Self-Attention ----
        if self._use_listwise_attn:
            cc_sim_pair = keras.ops.cast(
                keras.ops.stack([feats["cc_s1_sim"], feats["cc_title_sim"]], axis=-1),
                self.compute_dtype,
            )
            cc_bias = (
                self.cc_dist_bias(feats["cand_cand_dist_buckets"])
                + self.cc_cat_bias(feats["cand_cand_same_cat"])
                + keras.ops.cast(self.cc_sim_bias(cc_sim_pair), "float32")
            )  # (B, K, K, H)
            cc_bias = keras.ops.transpose(cc_bias, (0, 3, 1, 2))  # (B, H, K, K)
            for block in self.listwise_blocks:
                c = block(c, c, key_mask=cand_valid, pair_bias=cc_bias, training=training)

        # ---- Zero-Init Residual Scoring Head ----
        s1_total = keras.ops.sum(s1_scores, axis=-1)  # (B, K) float32
        delta = keras.ops.squeeze(self.score_head(self.final_norm(c)), axis=-1)  # (B, K) float32
        logits = self.stage1_alpha * s1_total + delta
        return keras.ops.where(cand_valid, logits, keras.ops.full_like(logits, -1e9))

    def ensure_built(self, k_candidates: int = 256, max_seq_len: int = 50, old_len: int = 0) -> None:
        if getattr(self, "_eager_built", False):
            return
        bs = len(keras.distribution.list_devices()) if keras.distribution.distribution() is not None else 1
        dummy = {
            "cand_ids": np.zeros((bs, k_candidates), dtype=np.int32),
            "stage1_scores": np.zeros((bs, k_candidates, NUM_STAGE1_SCORES), dtype=np.float32),
            "input_ids": np.zeros((bs, max_seq_len), dtype=np.int32),
            "timestamps": np.zeros((bs, max_seq_len), dtype=np.int32),
            "ratings": np.zeros((bs, max_seq_len), dtype=np.int32),
            "target_timestamps": np.zeros((bs,), dtype=np.int32),
        }
        if old_len > 0:
            dummy["old_ids"] = np.zeros((bs, old_len), dtype=np.int32)
        self(dummy, training=False)
        self._eager_built = True

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        y_i = keras.ops.cast(y, "int32")
        valid = keras.ops.greater_equal(y_i, 0)
        safe_y = keras.ops.where(valid, y_i, keras.ops.zeros_like(y_i))
        per_ex = keras.losses.sparse_categorical_crossentropy(safe_y, y_pred, from_logits=True)
        vf = keras.ops.cast(valid, per_ex.dtype)
        loss = keras.ops.sum(per_ex * vf) / keras.ops.maximum(keras.ops.sum(vf), 1.0)
        self._loss_tracker.update_state(loss)
        return loss

    def compute_metrics(self, x, y, y_pred, sample_weight=None):
        # Pass raw y (including -1 for Stage-1 misses, which naturally score 0 since top_idx >= 0)
        # so val_hr_at_10 / val_ndcg_at_10 are exact full-catalog metrics comparable to Stage-1.
        y_i = keras.ops.cast(y, "int32")
        self._hr_metric.update_state(y_i, y_pred, sample_weight=sample_weight)
        self._ndcg_metric.update_state(y_i, y_pred, sample_weight=sample_weight)
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [self._loss_tracker, self._hr_metric, self._ndcg_metric]


def build_reranker(
    *,
    vocab_size: int,
    item_metadata: dict,
    stage1_norm_table=None,
    title_embeddings=None,
    semantic_ids=None,
    semantic_codebook_size: int = 256,
    model_dim: int = 128,
    num_heads: int = 4,
    num_cross_layers: int = 2,
    num_listwise_layers: int = 2,
    dropout: float = 0.15,
    stage1_score_dropout: float = 0.15,
    use_cross_attn: bool = True,
    use_listwise_attn: bool = True,
    learning_rate: float = 1e-3,
    train_steps: int | None = None,
    steps_per_execution: int = 1,
) -> HSTUStage2Reranker:
    """Build and compile an :class:`HSTUStage2Reranker` with AdamW + CosineDecay."""
    if train_steps is not None and train_steps > 0:
        warmup = max(1, int(0.05 * train_steps))
        lr_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0,
            decay_steps=train_steps,
            alpha=0.1,
            warmup_target=learning_rate,
            warmup_steps=warmup,
        )
    else:
        lr_schedule = learning_rate

    model = HSTUStage2Reranker(
        vocab_size=vocab_size,
        item_metadata=item_metadata,
        stage1_norm_table=stage1_norm_table,
        title_embeddings=title_embeddings,
        semantic_ids=semantic_ids,
        semantic_codebook_size=semantic_codebook_size,
        model_dim=model_dim,
        num_heads=num_heads,
        num_cross_layers=num_cross_layers,
        num_listwise_layers=num_listwise_layers,
        dropout=dropout,
        stage1_score_dropout=stage1_score_dropout,
        use_cross_attn=use_cross_attn,
        use_listwise_attn=use_listwise_attn,
    )
    opt = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-2)
    opt.exclude_from_weight_decay(var_names=["emb", "bias", "stage1_alpha"])
    model.compile(optimizer=opt, steps_per_execution=steps_per_execution)
    return model
