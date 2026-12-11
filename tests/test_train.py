"""Train module tests.

All tests require Keras/TF and are marked @pytest.mark.slow.
Run on GPU machine with: uv run pytest -m slow
"""
import pytest


# ---------------------------------------------------------------------------
# LastNonPaddingToken
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_last_non_padding_token_basic():
    """Last non-zero position is extracted correctly."""
    import numpy as np
    import tensorflow as tf
    from hstu_rec.train import LastNonPaddingToken

    layer = LastNonPaddingToken()
    # batch=2, seq_len=4, dim=3
    hidden = tf.constant([
        [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
        [[5, 0, 0], [6, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], dtype=tf.float32)
    input_ids = tf.constant([
        [1, 2, 3, 4],  # last real token at index 3
        [7, 8, 0, 0],  # last real token at index 1
    ], dtype=tf.int32)
    out = layer(hidden, input_ids)
    np.testing.assert_allclose(np.asarray(out[0]), [4, 0, 0])
    np.testing.assert_allclose(np.asarray(out[1]), [6, 0, 0])


@pytest.mark.slow
def test_last_non_padding_token_single_real():
    """Sequence with only the first token real."""
    import numpy as np
    import tensorflow as tf
    from hstu_rec.train import LastNonPaddingToken

    layer = LastNonPaddingToken()
    hidden = tf.constant([[[9, 1, 2], [0, 0, 0], [0, 0, 0]]], dtype=tf.float32)
    input_ids = tf.constant([[5, 0, 0]], dtype=tf.int32)
    out = layer(hidden, input_ids)
    np.testing.assert_allclose(np.asarray(out[0]), [9, 1, 2])


@pytest.mark.slow
def test_last_non_padding_token_output_shape():
    import tensorflow as tf
    from hstu_rec.train import LastNonPaddingToken

    layer = LastNonPaddingToken()
    hidden = tf.zeros((8, 10, 32), dtype=tf.float32)
    input_ids = tf.ones((8, 10), dtype=tf.int32)
    out = layer(hidden, input_ids)
    assert out.shape == (8, 32)


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_build_model_output_shape():
    """Model output in eval mode is (batch, vocab_size + 1) — full logits."""
    import tensorflow as tf
    from hstu_rec.train import build_model

    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=50,
    )
    input_ids = tf.constant([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]], dtype=tf.int32)
    logits = model({"input_ids": input_ids}, training=False)
    assert logits.shape == (2, 11)  # vocab_size + 1


@pytest.mark.slow
def test_build_model_training_output_shape():
    """Model output in training mode is (batch, seq_len, model_dim) — all-position embeddings."""
    import tensorflow as tf
    from hstu_rec.train import build_model

    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=50,
    )
    input_ids = tf.constant([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]], dtype=tf.int32)
    seq_emb = model({"input_ids": input_ids}, training=True)
    assert seq_emb.shape == (2, 5, 16)  # (batch, seq_len, model_dim)


@pytest.mark.slow
def test_build_model_with_timestamps():
    """Model with use_timestamps=True accepts timestamps in input dict."""
    import tensorflow as tf
    from hstu_rec.train import build_model

    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=50,
        use_timestamps=True,
    )
    input_ids  = tf.constant([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]], dtype=tf.int32)
    timestamps = tf.constant([[100, 200, 300, 0, 0], [400, 500, 0, 0, 0]], dtype=tf.int32)
    logits = model({"input_ids": input_ids, "timestamps": timestamps}, training=False)
    assert logits.shape == (2, 11)  # vocab_size + 1


@pytest.mark.slow
def test_build_model_is_compiled():
    from hstu_rec.train import build_model

    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=50,
    )
    assert model.optimizer is not None


# ---------------------------------------------------------------------------
# train main() smoke test
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_train_main_smoke(tmp_path):
    """Write a tiny dataset, run model.fit() for a few steps without error."""
    import pandas as pd
    from pathlib import Path
    from hstu_rec.preprocess.tfrecords import write_tfrecords
    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.train import build_model

    config_path = Path(__file__).parent.parent / "configs" / "video_games.yaml"
    config = load_config(config_path)

    config.model.max_sequence_length = 4
    config.model.model_dim = 16
    config.model.num_heads = 2
    config.model.num_layers = 1
    config.training.batch_size = 2
    config.training.train_steps = 4
    config.training.steps_per_loop = 2
    config.training.steps_per_eval = 1
    config.training.num_sampled = 50

    rows = [{"user_id": f"u{u}", "parent_asin": f"A{i}", "timestamp": i}
            for u in range(4) for i in range(6)]
    write_tfrecords(pd.DataFrame(rows), max_seq_len=4, output_dir=str(tmp_path))

    vocab_size = int((tmp_path / "vocab_size.txt").read_text().strip())
    model = build_model(
        vocab_size=vocab_size,
        max_sequence_length=config.model.max_sequence_length,
        model_dim=config.model.model_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        dropout=0.0,
        learning_rate=config.model.learning_rate,
        num_sampled=config.training.num_sampled,
    )
    train_ds = make_data_factory(config, str(tmp_path), "train").make()
    val_ds = make_data_factory(config, str(tmp_path), "val").make()

    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=config.training.steps_per_loop,
        epochs=config.training.train_steps // config.training.steps_per_loop,
        validation_steps=config.training.steps_per_eval,
    )


@pytest.mark.slow
def test_sampled_softmax_loss_finite_and_masks_hits():
    """_sampled_softmax_loss returns finite scalar loss and skips padding ID 0."""
    import numpy as np
    import keras
    from hstu_rec.train import _sampled_softmax_loss

    rng = np.random.default_rng(0)
    emb_table = keras.ops.convert_to_tensor(rng.normal(size=(20, 8)).astype("float32"))
    user_emb = keras.ops.convert_to_tensor(rng.normal(size=(4, 8)).astype("float32"))
    targets = keras.ops.convert_to_tensor(np.array([1, 2, 3, 4], dtype="int32"))

    loss = _sampled_softmax_loss(emb_table, user_emb, targets, num_sampled=15)
    loss_val = float(keras.ops.convert_to_numpy(loss))
    assert np.isfinite(loss_val)
    assert loss_val > 0.0

    # Also test 3D all-position causal inputs with left-zero-padded targets
    seq_emb = keras.ops.convert_to_tensor(rng.normal(size=(2, 4, 8)).astype("float32"))
    seq_targets = keras.ops.convert_to_tensor(
        np.array([[0, 0, 3, 4], [0, 5, 6, 7]], dtype="int32")
    )
    seq_loss = _sampled_softmax_loss(emb_table, seq_emb, seq_targets, num_sampled=15)
    seq_loss_val = float(keras.ops.convert_to_numpy(seq_loss))
    assert np.isfinite(seq_loss_val)
    assert seq_loss_val > 0.0

    # Test in-batch negatives + log-Q popularity correction
    item_probs = np.zeros(20, dtype="float32")
    item_probs[1:] = 1.0 / 19.0
    ib_loss = _sampled_softmax_loss(
        emb_table, seq_emb, seq_targets, num_sampled=10,
        use_in_batch_negatives=True,
        item_probs=keras.ops.convert_to_tensor(item_probs),
    )
    ib_loss_val = float(keras.ops.convert_to_numpy(ib_loss))
    assert np.isfinite(ib_loss_val)
    assert ib_loss_val > 0.0


@pytest.mark.slow
def test_build_model_with_item_metadata():
    """Model with item_metadata fuses category/brand/price in both train and eval."""
    import numpy as np
    import tensorflow as tf
    from hstu_rec.train import build_model

    meta = {
        "category_ids": np.arange(11, dtype=np.int32) % 3,
        "brand_ids": np.arange(11, dtype=np.int32) % 4,
        "price_buckets": np.arange(11, dtype=np.int32) % 5,
        "num_categories": 3,
        "num_brands": 4,
        "num_price_buckets": 5,
    }
    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=8,
        use_in_batch_negatives=True,
        item_metadata=meta,
    )
    input_ids = tf.constant([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]], dtype=tf.int32)
    seq_emb = model({"input_ids": input_ids}, training=True)
    assert seq_emb.shape == (2, 5, 16)
    logits = model({"input_ids": input_ids}, training=False)
    assert logits.shape == (2, 11)
    # Padding column 0 must be masked to -1e9
    assert float(np.asarray(logits)[0, 0]) < -1e8


@pytest.mark.slow
def test_build_model_with_ratings_and_title_embeddings():
    """Model with use_ratings=True and title_embeddings runs train & eval forward passes."""
    import numpy as np
    import tensorflow as tf
    from hstu_rec.train import build_model

    rng = np.random.default_rng(7)
    title_embs = rng.normal(size=(11, 32)).astype(np.float32)
    title_embs[0] = 0.0

    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=8,
        use_ratings=True,
        title_embeddings=title_embs,
    )
    inputs = {
        "input_ids": tf.constant([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]], dtype=tf.int32),
        "ratings": tf.constant([[0, 0, 5, 4, 1], [0, 5, 5, 3, 2]], dtype=tf.int32),
    }
    seq_emb = model(inputs, training=True)
    assert seq_emb.shape == (2, 5, 16)
    targets = tf.constant([[0, 0, 2, 3, 4], [0, 5, 6, 7, 8]], dtype=tf.int32)
    loss = model.compute_loss(x=inputs, y=targets, y_pred=seq_emb, training=True)
    assert np.isfinite(float(np.asarray(loss)))
    logits = model(inputs, training=False)
    assert logits.shape == (2, 11)
    assert float(np.asarray(logits)[0, 0]) < -1e8


@pytest.mark.slow
def test_build_model_with_spatial_bias_and_periodic_time():
    """Model with use_spatial_bias=True and use_periodic_time=True runs train & eval."""
    import numpy as np
    import tensorflow as tf
    from hstu_rec.train import build_model

    meta = {
        "category_ids": np.arange(11, dtype=np.int32) % 3,
        "brand_ids": np.arange(11, dtype=np.int32) % 4,
        "price_buckets": np.arange(11, dtype=np.int32) % 5,
        "latitudes": np.array([0.0] + [40.70 + 0.01 * i for i in range(10)], dtype=np.float32),
        "longitudes": np.array([0.0] + [-74.00 + 0.01 * i for i in range(10)], dtype=np.float32),
        "geo_neighbors": np.tile(np.arange(1, 5, dtype=np.int32), (11, 1)),
        "num_categories": 3,
        "num_brands": 4,
        "num_price_buckets": 5,
    }
    model = build_model(
        vocab_size=10,
        max_sequence_length=5,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=8,
        use_timestamps=True,
        use_periodic_time=True,
        use_spatial_bias=True,
        use_candidate_distance_bias=True,
        num_geo_negatives=3,
        item_metadata=meta,
    )
    inputs = {
        "input_ids": tf.constant([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]], dtype=tf.int32),
        "timestamps": tf.constant(
            [[0, 0, 1_700_000_000, 1_700_003_600, 1_700_086_400],
             [0, 1_700_000_000, 1_700_010_000, 1_700_020_000, 1_700_030_000]],
            dtype=tf.int32,
        ),
    }
    seq_emb = model(inputs, training=True)
    assert seq_emb.shape == (2, 5, 16)
    targets = tf.constant([[0, 0, 2, 3, 4], [0, 5, 6, 7, 8]], dtype=tf.int32)
    loss = model.compute_loss(x=inputs, y=targets, y_pred=seq_emb, training=True)
    assert np.isfinite(float(np.asarray(loss)))
    logits = model(inputs, training=False)
    assert logits.shape == (2, 11)
    assert float(np.asarray(logits)[0, 0]) < -1e8


@pytest.mark.slow
def test_geo_negatives_apply_log_q_correction():
    """Large vocab_size >> k_pool should downweight geo_neg_logits via log((V-1)/K)."""
    import numpy as np
    from hstu_rec.losses import sampled_softmax_loss

    # Identical embeddings for all items so cosine similarity = 1.0 everywhere
    vocab_size = 10_001
    emb_table = np.ones((vocab_size, 8), dtype=np.float32)
    user_emb = np.ones((2, 8), dtype=np.float32) / np.sqrt(8.0)
    targets = np.array([1, 2], dtype=np.int32)
    anchors = np.array([3, 4], dtype=np.int32)
    # 4-NN pool (K=4), vocab_size-1=10000 => log_q_geo = log(2500) ≈ 7.82
    geo_neighbors = np.tile(np.array([5, 6, 7, 8], dtype=np.int32), (vocab_size, 1))

    loss_no_geo = float(np.asarray(sampled_softmax_loss(
        emb_table=emb_table,
        user_emb=user_emb,
        targets=targets,
        num_sampled=10,
        seed=0,
        temperature=1.0,
        anchor_ids=anchors,
    )))
    loss_with_geo = float(np.asarray(sampled_softmax_loss(
        emb_table=emb_table,
        user_emb=user_emb,
        targets=targets,
        num_sampled=10,
        seed=0,
        temperature=1.0,
        anchor_ids=anchors,
        geo_neighbors=geo_neighbors,
        num_geo_negatives=4,
    )))
    # Without log_q_geo, 4 equal-logit negatives would increase loss by ~log(15/11) ≈ 0.31;
    # with log_q_geo = log(2500), each geo neg contributes only 1/2500 as much (< 0.005).
    assert abs(loss_with_geo - loss_no_geo) < 0.01


@pytest.mark.slow
def test_decoupled_geo_loss_weight_active_and_unbiased():
    """geo_loss_weight > 0 adds an uncrushed pure-cosine local loss without biasing item_bias."""
    import math
    import jax
    import numpy as np
    from hstu_rec.losses import sampled_softmax_loss

    vocab_size = 10_001
    emb_table = np.ones((vocab_size, 8), dtype=np.float32)
    user_emb = np.ones((2, 8), dtype=np.float32) / np.sqrt(8.0)
    targets = np.array([1, 2], dtype=np.int32)
    anchors = np.array([3, 4], dtype=np.int32)
    geo_neighbors = np.tile(np.array([5, 6, 7, 8], dtype=np.int32), (vocab_size, 1))

    loss_no_geo = float(np.asarray(sampled_softmax_loss(
        emb_table=emb_table,
        user_emb=user_emb,
        targets=targets,
        num_sampled=10,
        seed=0,
        temperature=1.0,
        anchor_ids=anchors,
    )))
    w = 0.25
    loss_decoupled = float(np.asarray(sampled_softmax_loss(
        emb_table=emb_table,
        user_emb=user_emb,
        targets=targets,
        num_sampled=10,
        seed=0,
        temperature=1.0,
        anchor_ids=anchors,
        geo_neighbors=geo_neighbors,
        num_geo_negatives=4,
        geo_loss_weight=w,
    )))
    # All cosines equal -> local CE = log(1 + 4) = log(5), weighted by w
    expected_delta = w * math.log(5.0)
    assert abs((loss_decoupled - loss_no_geo) - expected_delta) < 1e-4

    # Verify item_bias and temperature gradients are identical with/without decoupled local loss
    def _loss_for_bias_temp(item_bias, temp, weight):
        return sampled_softmax_loss(
            emb_table=emb_table,
            user_emb=user_emb,
            targets=targets,
            num_sampled=10,
            seed=0,
            temperature=temp,
            anchor_ids=anchors,
            geo_neighbors=geo_neighbors,
            num_geo_negatives=4,
            geo_loss_weight=weight,
            item_bias=item_bias,
        )

    item_bias0 = np.zeros((vocab_size,), dtype=np.float32)
    g_bias_0, g_temp_0 = jax.grad(
        lambda b, t: sampled_softmax_loss(
            emb_table=emb_table,
            user_emb=user_emb,
            targets=targets,
            num_sampled=10,
            seed=0,
            temperature=t,
            anchor_ids=anchors,
            item_bias=b,
        ),
        argnums=(0, 1),
    )(item_bias0, np.float32(0.05))
    g_bias_w, g_temp_w = jax.grad(
        lambda b, t: _loss_for_bias_temp(b, t, w), argnums=(0, 1)
    )(item_bias0, np.float32(0.05))
    np.testing.assert_allclose(np.asarray(g_bias_w), np.asarray(g_bias_0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(g_temp_w), np.asarray(g_temp_0), atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["low_rank", "sid_hybrid"])
def test_compressed_item_embedding_modes_train_and_eval(mode, tmp_path):
    """CompressedItemEmbedding (low_rank, sid_hybrid) trains, saves, reloads, and chunks identically."""
    import numpy as np
    from hstu_rec.model import build_model

    rng = np.random.default_rng(123)
    V = 32
    sids = np.zeros((V + 1, 3), dtype=np.int32)
    sids[1:] = rng.integers(1, 5, size=(V, 3), dtype=np.int32)
    model = build_model(
        vocab_size=V,
        max_sequence_length=6,
        model_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=8,
        semantic_ids=sids,
        semantic_codebook_size=4,
        item_embedding_mode=mode,
        item_embedding_dim=8,
        item_hash_buckets=16,
    )
    x = {"input_ids": rng.integers(1, V + 1, size=(4, 6), dtype=np.int32)}
    y = rng.integers(1, V + 1, size=(4, 6), dtype=np.int32)
    hist = model.fit(x, y, batch_size=2, epochs=1, verbose=0)
    assert np.isfinite(float(hist.history["loss"][0]))

    # Chunked lookup must match direct lookup
    full_via_call = np.asarray(model.hstu.item_embedding(np.arange(V + 1, dtype=np.int32)))
    full_via_chunk = np.asarray(model.base_embedding_chunk(0, V + 1))
    np.testing.assert_allclose(full_via_chunk, full_via_call, atol=1e-5)

    # Save + reload roundtrip
    w_path = tmp_path / f"{mode}.weights.h5"
    model.save_weights(w_path)
    logits_before = np.asarray(model(x, training=False))

    model2 = build_model(
        vocab_size=V,
        max_sequence_length=6,
        model_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        num_sampled=8,
        semantic_ids=sids,
        semantic_codebook_size=4,
        item_embedding_mode=mode,
        item_embedding_dim=8,
        item_hash_buckets=16,
    )
    model2.ensure_built()
    model2.load_weights(w_path)
    logits_after = np.asarray(model2(x, training=False))
    np.testing.assert_allclose(logits_after, logits_before, atol=1e-5)


@pytest.mark.slow
def test_candidate_category_bias_and_neighbor_context_zero_init_and_roundtrip(tmp_path):
    """CandidateCategoryBias & LocalNeighborCrossAttention start at exact identity and roundtrip."""
    import numpy as np
    from hstu_rec.encoders import CandidateCategoryBias, LocalNeighborCrossAttention
    from hstu_rec.model import build_model

    rng = np.random.default_rng(99)
    V = 32
    meta = {
        "category_ids": rng.integers(1, 6, size=(V + 1,), dtype=np.int32),
        "brand_ids": rng.integers(1, 6, size=(V + 1,), dtype=np.int32),
        "price_buckets": rng.integers(1, 4, size=(V + 1,), dtype=np.int32),
        "latitudes": rng.uniform(40.5, 41.0, size=(V + 1,)).astype(np.float32),
        "longitudes": rng.uniform(-74.2, -73.7, size=(V + 1,)).astype(np.float32),
        "geo_neighbors": rng.integers(1, V + 1, size=(V + 1, 8), dtype=np.int32),
        "num_categories": 6,
        "num_brands": 6,
        "num_price_buckets": 4,
    }
    sids = np.zeros((V + 1, 3), dtype=np.int32)
    sids[1:] = rng.integers(1, 9, size=(V, 3), dtype=np.int32)

    # Zero-init checks
    ccb = CandidateCategoryBias(meta, model_dim=32)
    u = rng.normal(size=(4, 32)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(ccb(u)), 0.0, atol=1e-6)

    lnc = LocalNeighborCrossAttention(meta, model_dim=32, k_neighbors=4, semantic_ids=sids, semantic_codebook_size=8)
    seq_h = rng.normal(size=(4, 6, 32)).astype(np.float32)
    seq_ids = rng.integers(1, V + 1, size=(4, 6), dtype=np.int32)
    np.testing.assert_allclose(np.asarray(lnc(seq_h, seq_ids)), seq_h, atol=1e-6)

    # End-to-end fit + save + reload
    model = build_model(
        vocab_size=V, max_sequence_length=6, model_dim=32, num_heads=4, num_layers=1,
        dropout=0.0, learning_rate=1e-3, num_sampled=8, item_metadata=meta,
        use_candidate_distance_bias=True, use_candidate_category_bias=True,
        use_neighbor_context=True, neighbor_context_k=4,
        semantic_ids=sids, semantic_codebook_size=8,
        item_embedding_mode="low_rank", item_embedding_dim=8,
    )
    x = {"input_ids": seq_ids}
    y = rng.integers(1, V + 1, size=(4, 6), dtype=np.int32)
    hist = model.fit(x, y, batch_size=2, epochs=1, verbose=0)
    assert np.isfinite(float(hist.history["loss"][0]))
    w_path = tmp_path / "local_rank.weights.h5"
    model.save_weights(w_path)
    logits_before = np.asarray(model(x, training=False))

    model2 = build_model(
        vocab_size=V, max_sequence_length=6, model_dim=32, num_heads=4, num_layers=1,
        dropout=0.0, learning_rate=1e-3, num_sampled=8, item_metadata=meta,
        use_candidate_distance_bias=True, use_candidate_category_bias=True,
        use_neighbor_context=True, neighbor_context_k=4,
        semantic_ids=sids, semantic_codebook_size=8,
        item_embedding_mode="low_rank", item_embedding_dim=8,
    )
    model2.ensure_built()
    model2.load_weights(w_path)
    np.testing.assert_allclose(np.asarray(model2(x, training=False)), logits_before, atol=1e-5)
