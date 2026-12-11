"""Core HSTU transformer layers, temporal/positional biases, and public layer re-exports."""
from __future__ import annotations

import keras

# Re-export split submodules so existing `from hstu_rec.layers import ...` stays backwards-compatible.
from hstu_rec.encoders import (  # noqa: F401
    CandidateCategoryBias,
    CompressedItemEmbedding,
    HistoryProfileEncoder,
    ItemMetadataEncoder,
    LastNonPaddingToken,
    LocalNeighborCrossAttention,
    TargetTimeConditioner,
)
from hstu_rec.spatial import (  # noqa: F401
    CandidateDistanceBias,
    RelativeSpatialDistanceBias,
    _causal_cummin,
    _chord_dist_km,
    _unit_sphere_xyz,
)
from hstu_rec.static_tables import (  # noqa: F401
    _TrainableOnlySerializationMixin,
    add_static_table,
    to_replicated_tensor,
)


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
        item_embedding_layer=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._vocab_size = vocab_size
        self._model_dim = model_dim
        self._scale_by_sqrt_dim = scale_by_sqrt_dim
        self._add_head = add_head
        self._meta_encoder = meta_encoder

        self.item_embedding = (
            item_embedding_layer
            if item_embedding_layer is not None
            else keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=model_dim,
                embeddings_initializer=keras.initializers.RandomNormal(stddev=0.02),
                dtype=self.dtype_policy,
                name="item_embedding",
            )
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
        raw_table = (
            self.item_embedding.full_table()
            if hasattr(self.item_embedding, "full_table")
            else self.item_embedding.embeddings
        )
        emb_w = keras.ops.cast(raw_table, embeddings.dtype)
        return keras.ops.matmul(embeddings, keras.ops.transpose(emb_w))

    def compute_output_shape(self, inputs_shape):
        output_dim = self._vocab_size if self._add_head else self._model_dim
        return (*inputs_shape, output_dim)
