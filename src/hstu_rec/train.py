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
    neg_logits = keras.ops.where(accidental_hits, -1e9, neg_logits)

    # True item is always at position 0  → label is always 0
    all_logits = keras.ops.concatenate([true_logits, neg_logits], axis=1)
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
    from recml.layers.keras.hstu import HSTU
    from recml.layers.keras import utils as hstu_utils
    from hstu_rec.metrics import HRAtK, NDCGAtK

    vocab_size_with_pad = vocab_size + 1  # index 0 = padding
    probs_tensor = (
        keras.ops.convert_to_tensor(item_probs, dtype="float32")
        if item_probs is not None
        else None
    )

    class _ItemMetadataEncoder(keras.layers.Layer):
        """Maps item IDs to projected metadata and/or title semantic embeddings."""

        def __init__(self, meta: dict | None, title_embs, out_dim: int, **kwargs):
            super().__init__(**kwargs)
            self._has_meta = meta is not None
            self._has_titles = title_embs is not None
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
            if self._has_titles:
                t = self.title_proj(self._title_embs)
                out = t if out is None else out + t
            return out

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

            action_embeddings = None
            if self.rating_embedding is not None:
                ratings = keras.ops.cast(inputs["ratings"], "int32")
                # Zero out padding positions so padding tokens stay unaffected
                mask_f = keras.ops.cast(keras.ops.expand_dims(padding_mask, -1), "float32")
                action_embeddings = self.rating_embedding(ratings) * mask_f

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
