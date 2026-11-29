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
    emb_table, user_emb, targets, num_sampled, seed=None, temperature: float = 0.05
):
    """Sampled softmax loss with L2-normalised cosine similarity (backend-agnostic).

    Supports both single-position ``(batch, model_dim)`` / ``(batch,)`` and
    all-position causal ``(batch, seq_len, model_dim)`` / ``(batch, seq_len)``.
    Positions where ``targets == 0`` (padding) are masked out of the loss.

    Args:
        emb_table:   float tensor ``(vocab_size+1, model_dim)``
        user_emb:    float tensor ``(..., model_dim)`` (already L2-normalised)
        targets:     int tensor   ``(...)`` — 1-indexed true item IDs (0 = padding)
        num_sampled: number of randomly-sampled negatives per step
        seed:        ``keras.random.SeedGenerator`` (required for JAX tracing)
        temperature: softmax temperature scaling cosine similarities

    Returns:
        Scalar mean loss over non-padding positions.
    """
    import keras

    vocab_size = keras.ops.shape(emb_table)[0]
    model_dim = keras.ops.shape(user_emb)[-1]

    # Flatten leading dims (batch,) or (batch, seq_len) → (N,)
    flat_user = keras.ops.reshape(user_emb, (-1, model_dim))
    flat_targets = keras.ops.reshape(targets, (-1,))
    n_pos = keras.ops.shape(flat_targets)[0]

    # Sample negatives uniformly from real item IDs 1..vocab_size-1 (skip padding 0)
    sampled_ids = keras.random.randint(
        shape=(num_sampled,), minval=1, maxval=vocab_size, dtype="int32", seed=seed
    )

    # True item logits: cosine(user_emb[i], emb_table[targets[i]]) / tau  → (N, 1)
    true_emb = _l2_normalize(keras.ops.take(emb_table, flat_targets, axis=0))
    true_logits = keras.ops.sum(flat_user * true_emb, axis=-1, keepdims=True) / temperature

    # Sampled logits: (flat_user @ sampled_emb.T) / tau  → (N, num_sampled)
    sampled_emb = _l2_normalize(keras.ops.take(emb_table, sampled_ids, axis=0))
    sampled_logits = (
        keras.ops.matmul(flat_user, keras.ops.transpose(sampled_emb)) / temperature
    )

    # Mask accidental hits where a sampled negative equals the position's true target
    accidental_hits = keras.ops.equal(
        keras.ops.expand_dims(sampled_ids, axis=0),
        keras.ops.expand_dims(flat_targets, axis=1),
    )
    sampled_logits = keras.ops.where(accidental_hits, -1e9, sampled_logits)

    # True item is always at position 0  → label is always 0
    all_logits = keras.ops.concatenate([true_logits, sampled_logits], axis=1)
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
) -> "keras.Model":
    """Build and compile the HSTU next-item prediction model.

    Training uses sampled softmax (``num_sampled`` negatives per step).
    Evaluation uses full-vocabulary logits and tracks NDCG@10.

    Args:
        vocab_size: Number of real items (padding token 0 is excluded).
        max_sequence_length: Length of ``input_ids`` sequences.
        model_dim: Embedding / hidden dimension.
        num_heads: HSTU attention heads.
        num_layers: HSTU blocks.
        dropout: Dropout rate.
        learning_rate: Adam learning rate.
        num_sampled: Negative samples per training step.

    Returns:
        Compiled Keras model.  Input: ``{"input_ids": int32[batch, max_seq_len]}``.
        Eval output: logits ``float32[batch, vocab_size+1]``.
    """
    import keras
    import keras_hub
    from recml.layers.keras.hstu import HSTU
    from recml.layers.keras import utils as hstu_utils
    from hstu_rec.metrics import HRAtK, NDCGAtK

    vocab_size_with_pad = vocab_size + 1  # index 0 = padding

    # Thin HSTU subclass fixing three upstream RecML issues:
    # 1. Forwards attention_bias to each HSTUBlock (upstream HSTU.call omits it).
    # 2. Removes duplicate pre-block self.final_norm call.
    # 3. Uses tie_weights=True on item_embedding to avoid allocating a dead 2x
    #    reverse_embeddings table when add_head=False.
    class _TimestampHSTU(HSTU):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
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
            training=False,
        ):
            embeddings = self.item_embedding(inputs)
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
        """HSTU recommender with sampled softmax training and NDCG@10 eval."""

        def __init__(self):
            super().__init__(name="hstu_rec")
            self._vocab_size = vocab_size
            self._model_dim = model_dim
            # Always use _TimestampHSTU — it accepts attention_bias=None and
            # behaves identically to HSTU when no bias is supplied.
            self.hstu = _TimestampHSTU(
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
            """Item embedding matrix ``(vocab_size+1, model_dim)``."""
            return self.hstu.item_embedding.embeddings

        def call(self, inputs, training=False):
            """Forward pass.

            Returns:
                training=True:  user embedding ``(batch, model_dim)`` —
                    cheaper than a full vocab projection; used by
                    ``compute_loss`` for sampled softmax.
                training=False: full logits ``(batch, vocab_size+1)`` —
                    used for NDCG@10 and inference.
            """
            input_ids = inputs["input_ids"]
            padding_mask = keras.ops.cast(input_ids, "bool")

            attention_bias = None
            if self.time_bias is not None:
                # timestamps: (batch, seq_len) int32 Unix seconds
                # RelativeBucketedTimeAndPositionBasedBias computes pairwise
                # log-bucketed time differences → (batch, seq_len, seq_len)
                timestamps = keras.ops.cast(inputs["timestamps"], "int32")
                attention_bias = self.time_bias(timestamps)

            seq_out = self.hstu(
                input_ids,
                padding_mask=padding_mask,
                attention_bias=attention_bias,
                training=training,
            )
            if training:
                # All-position causal representations: (batch, seq_len, model_dim)
                return _l2_normalize(seq_out)
            user_emb = _l2_normalize(self.last_token(seq_out, input_ids))
            # Tied L2-normalised cosine projection scaled by temperature (0.05)
            norm_table = _l2_normalize(self.embedding_table)
            logits = keras.ops.matmul(user_emb, keras.ops.transpose(norm_table)) / 0.05
            # Mask padding token ID 0 so it can never appear in top-K recommendations
            batch_size = keras.ops.shape(logits)[0]
            pad_col = keras.ops.full((batch_size, 1), -1e9, dtype=logits.dtype)
            return keras.ops.concatenate([pad_col, logits[:, 1:]], axis=1)

        def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
            """Loss computation — the primary gradient customisation point.

            During training ``y_pred`` is user embedding (batch, model_dim);
            sampled softmax avoids the full vocab projection.
            During eval ``y_pred`` is full logits (batch, vocab_size+1);
            standard sparse CE is used to track val_loss.
            """
            if training:
                loss = _sampled_softmax_loss(
                    self.embedding_table, y_pred, y, num_sampled,
                    seed=self._seed_generator,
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
            learning_rate=lr_schedule, weight_decay=1e-4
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
    from hstu_rec.dataset import load_config, make_data_factory

    config = load_config(config_path)

    vocab_size_path = Path(data_dir) / "vocab_size.txt"
    if not vocab_size_path.exists():
        raise FileNotFoundError(
            f"vocab_size.txt not found in {data_dir}. Run preprocess first."
        )
    vocab_size = int(vocab_size_path.read_text().strip())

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
