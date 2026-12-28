"""Fast unit tests for Stage-2 reranker cross-features, Step-0 parity, and evaluation (NumPy backend)."""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "numpy")

import numpy as np


def _synthetic_meta(vocab_size: int = 40, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    n = vocab_size + 1
    lats = np.r_[0.0, rng.uniform(40.70, 40.80, vocab_size)].astype(np.float32)
    lons = np.r_[0.0, rng.uniform(-74.02, -73.92, vocab_size)].astype(np.float32)
    cats = np.r_[0, rng.integers(1, 8, vocab_size)].astype(np.int32)
    multi_cats = np.zeros((n, 3), dtype=np.int32)
    multi_cats[:, 0] = cats
    multi_cats[1:, 1] = rng.integers(0, 8, vocab_size)
    multi_cats[1:, 2] = rng.integers(0, 8, vocab_size)
    return {
        "latitudes": lats,
        "longitudes": lons,
        "category_ids": cats,
        "multi_category_ids": multi_cats,
        "brand_ids": np.r_[0, rng.integers(1, 6, vocab_size)].astype(np.int32),
        "price_buckets": np.r_[0, rng.integers(1, 5, vocab_size)].astype(np.int32),
        "avg_ratings": np.r_[0.0, rng.uniform(2.5, 5.0, vocab_size)].astype(np.float32),
        "num_reviews": np.r_[0.0, rng.uniform(5.0, 2000.0, vocab_size)].astype(np.float32),
        "num_categories": 8,
        "num_brands": 6,
        "num_price_buckets": 8,
    }


def _synthetic_batch(vocab_size: int = 40, b: int = 3, k: int = 12, seq_len: int = 8, old_len: int = 4):
    rng = np.random.default_rng(11)
    input_ids = rng.integers(1, vocab_size + 1, size=(b, seq_len)).astype(np.int32)
    input_ids[0, :3] = 0  # left-padding test
    old_ids = rng.integers(1, vocab_size + 1, size=(b, old_len)).astype(np.int32)
    old_ids[1, :] = 0  # user with no old_ids
    base_ts = 1_600_000_000
    ts = np.cumsum(rng.integers(3600, 86400, size=(b, seq_len)), axis=1).astype(np.int32) + base_ts
    ts = np.where(input_ids > 0, ts, 0)
    ratings = np.where(input_ids > 0, rng.integers(1, 6, size=(b, seq_len)), 0).astype(np.int32)
    target_ts = (ts[:, -1] + 7200).astype(np.int32)
    cand_ids = np.stack([rng.choice(np.arange(1, vocab_size + 1), size=k, replace=False) for _ in range(b)]).astype(np.int32)
    s1_scores = rng.normal(0.0, 1.5, size=(b, k, 5)).astype(np.float32)
    return {
        "cand_ids": cand_ids,
        "stage1_scores": s1_scores,
        "input_ids": input_ids,
        "timestamps": ts,
        "ratings": ratings,
        "target_timestamps": target_ts,
        "old_ids": old_ids,
    }


def test_reranker_feature_extractor_shapes_and_finiteness():
    from hstu_rec.reranker.features import NUM_CROSS_FEATURES, RerankerFeatureExtractor

    meta = _synthetic_meta(40)
    batch = _synthetic_batch(40, b=3, k=12, seq_len=8, old_len=4)
    rng = np.random.default_rng(19)
    s1_t = rng.normal(0.0, 1.0, size=(41, 16)).astype(np.float32)
    title_t = rng.normal(0.0, 1.0, size=(41, 24)).astype(np.float32)
    fe = RerankerFeatureExtractor(meta, vocab_size=40)
    out = fe(
        **batch,
        cand_s1_emb=s1_t[batch["cand_ids"]],
        hist_s1_emb=s1_t[batch["input_ids"]],
        old_s1_emb=s1_t[batch["old_ids"]],
        cand_title_emb=title_t[batch["cand_ids"]],
        hist_title_emb=title_t[batch["input_ids"]],
    )

    cf = np.asarray(out["cross_feats"])
    assert cf.shape == (3, 12, NUM_CROSS_FEATURES)
    assert NUM_CROSS_FEATURES == 47
    assert np.isfinite(cf).all()
    # Last 12 dense similarity features should be non-zero when embeddings are provided
    assert np.any(np.abs(cf[:, :, -12:]) > 1e-4)
    assert np.asarray(out["ch_s1_sim"]).shape == (3, 12, 8)
    assert np.asarray(out["ch_title_sim"]).shape == (3, 12, 8)
    assert np.asarray(out["cc_s1_sim"]).shape == (3, 12, 12)
    assert np.asarray(out["cc_title_sim"]).shape == (3, 12, 12)
    assert np.asarray(out["cand_hist_dist_buckets"]).shape == (3, 12, 8)
    assert np.asarray(out["cand_hist_cat_match"]).shape == (3, 12, 8)
    assert np.asarray(out["cand_hist_hour_diff"]).shape == (3, 12, 8)
    assert np.asarray(out["cand_cand_dist_buckets"]).shape == (3, 12, 12)
    assert np.asarray(out["cand_cand_same_cat"]).shape == (3, 12, 12)
    # No trainable weights — static tables only
    assert len(fe.trainable_weights) == 0


def test_reranker_zero_init_matches_stage1_exactly():
    from hstu_rec.reranker.model import HSTUStage2Reranker

    meta = _synthetic_meta(40)
    batch = _synthetic_batch(40, b=3, k=12, seq_len=8, old_len=4)
    rng = np.random.default_rng(3)
    s1_table = rng.normal(0.0, 0.1, size=(41, 16)).astype(np.float32)
    title_embs = rng.normal(0.0, 0.1, size=(41, 24)).astype(np.float32)
    sem_ids = np.r_[np.zeros((1, 3), dtype=np.int32), rng.integers(1, 17, size=(40, 3), dtype=np.int32)]

    for use_cross, use_list in [(True, True), (True, False), (False, False)]:
        rr = HSTUStage2Reranker(
            vocab_size=40,
            item_metadata=meta,
            stage1_norm_table=s1_table,
            title_embeddings=title_embs,
            semantic_ids=sem_ids,
            semantic_codebook_size=16,
            model_dim=32,
            num_heads=4,
            num_cross_layers=1,
            num_listwise_layers=1,
            use_cross_attn=use_cross,
            use_listwise_attn=use_list,
        )
        logits = np.asarray(rr(batch, training=False))
        expected = batch["stage1_scores"].sum(axis=-1)
        assert logits.shape == (3, 12)
        assert np.allclose(logits, expected, atol=1e-5)


def test_reranker_masks_padded_candidates_and_excludes_static_tables_from_serialization():
    from hstu_rec.reranker.model import HSTUStage2Reranker

    meta = _synthetic_meta(40)
    batch = _synthetic_batch(40, b=2, k=12, seq_len=8, old_len=4)
    batch["cand_ids"][0, -2:] = 0  # two padded candidate slots

    rr = HSTUStage2Reranker(
        vocab_size=40,
        item_metadata=meta,
        model_dim=32,
        num_heads=4,
        num_cross_layers=1,
        num_listwise_layers=1,
    )
    logits = np.asarray(rr(batch, training=False))
    assert (logits[0, -2:] < -1e8).all()
    assert np.isfinite(logits[0, :-2]).all()

    # Static tables must be excluded from save_own_variables
    store: dict = {}
    rr.save_own_variables(store)
    saved_shapes = [np.asarray(v).shape for v in store.values()]
    assert (41, 3) not in saved_shapes  # _multi_cat / _pts excluded


def test_evaluate_reranker_step0_matches_stage1_and_handles_misses():
    from hstu_rec.reranker.evaluate import evaluate_reranker
    from hstu_rec.reranker.model import HSTUStage2Reranker

    meta = _synthetic_meta(40)
    batch = _synthetic_batch(40, b=4, k=12, seq_len=8, old_len=4)
    # 2 hits (positions 0 and 11), 2 Stage-1 misses (-1)
    y = np.array([0, 11, -1, -1], dtype=np.int32)
    rr = HSTUStage2Reranker(
        vocab_size=40,
        item_metadata=meta,
        model_dim=32,
        num_heads=4,
        num_cross_layers=1,
        num_listwise_layers=1,
    )
    res = evaluate_reranker(rr, [(batch, y)], max_seq_len=8)
    assert res["n_users"] == 4
    assert np.isclose(res["stage1_recall_at_k"], 0.5)
    assert np.isclose(res["stage1_hr@10"], res["stage2_hr@10"])
    assert np.isclose(res["stage1_ndcg@10"], res["stage2_ndcg@10"])
    assert res["paired_vs_stage1"]["delta_hr@10"] == 0.0
