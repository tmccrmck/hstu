"""Vectorized User x Candidate cross-feature extraction for Stage-2 reranking.

Computes 35 dense float32 cross-features per candidate plus pairwise attention bias
bucket tensors for Candidate->History cross-attention and Candidate<->Candidate
listwise self-attention—entirely on-the-fly in Keras ops from existing static
item tables (zero extra disk preprocessing).
"""
from __future__ import annotations

import keras
import numpy as np

from hstu_rec.spatial import _chord_dist_km, _unit_sphere_xyz
from hstu_rec.static_tables import _TrainableOnlySerializationMixin, add_static_table

NUM_STAGE1_SCORES = 5
NUM_CROSS_FEATURES = 47
DIST_NUM_BUCKETS = 32


def _dist_buckets(dist_km, pair_valid, num_buckets: int = DIST_NUM_BUCKETS):
    """Quantise Haversine/chord distances (km) into ``1..num_buckets`` (``0`` = invalid)."""
    buckets = keras.ops.floor(keras.ops.log2(1.0 + dist_km * 10.0)) + 1.0
    buckets = keras.ops.cast(keras.ops.clip(buckets, 1.0, float(num_buckets)), "int32")
    return keras.ops.where(pair_valid, buckets, keras.ops.zeros_like(buckets))


def _delta_time_buckets(delta_sec, valid_mask):
    """Log-bucket elapsed seconds into ``1..128`` (``0`` = invalid), matching TargetTimeConditioner."""
    clipped = keras.ops.clip(keras.ops.cast(keras.ops.maximum(delta_sec, 0), "float32"), 1.0, 1e9)
    b = keras.ops.cast(
        keras.ops.clip(keras.ops.floor(keras.ops.log(clipped) / 0.301) + 1.0, 1.0, 128.0),
        "int32",
    )
    return keras.ops.where(valid_mask, b, keras.ops.zeros_like(b))


def _safe_min_dist(dist_km, valid_mask, fallback_km: float = 200.0):
    """Masked minimum along last axis, returning ``fallback_km`` when no entries are valid."""
    inf_val = keras.ops.full_like(dist_km, 1e6)
    masked = keras.ops.where(valid_mask, dist_km, inf_val)
    min_d = keras.ops.min(masked, axis=-1)
    any_v = keras.ops.any(valid_mask, axis=-1)
    return keras.ops.where(any_v, min_d, keras.ops.full_like(min_d, fallback_km))


def _safe_max_sim(sim, valid_mask):
    """Masked maximum similarity along last axis, returning ``0.0`` when no entries are valid."""
    masked = keras.ops.where(valid_mask, sim, keras.ops.full_like(sim, -1e4))
    max_s = keras.ops.max(masked, axis=-1)
    any_v = keras.ops.any(valid_mask, axis=-1)
    return keras.ops.where(any_v, max_s, keras.ops.zeros_like(max_s))


def _safe_mean_sim(sim, valid_mask):
    """Masked mean similarity along last axis, returning ``0.0`` when no entries are valid."""
    vf = keras.ops.cast(valid_mask, "float32")
    cnt = keras.ops.sum(vf, axis=-1)
    return keras.ops.where(
        keras.ops.greater(cnt, 0.0),
        keras.ops.sum(sim * vf, axis=-1) / keras.ops.maximum(cnt, 1.0),
        keras.ops.zeros_like(cnt),
    )


def _l2_norm_fast(x):
    """L2-normalise along last axis in float32, returning original dtype for fast Tensor Core matmuls."""
    xf = keras.ops.cast(x, "float32")
    n = keras.ops.sqrt(keras.ops.sum(keras.ops.square(xf), axis=-1, keepdims=True) + 1e-6)
    return keras.ops.cast(xf / n, x.dtype)


def _row_zscore(x, valid_mask):
    """Per-user z-score along candidate axis ``axis=-1`` with zero fallback."""
    vf = keras.ops.cast(valid_mask, "float32")
    denom = keras.ops.maximum(keras.ops.sum(vf, axis=-1, keepdims=True), 1.0)
    mean = keras.ops.sum(x * vf, axis=-1, keepdims=True) / denom
    var = keras.ops.sum(keras.ops.square((x - mean) * vf), axis=-1, keepdims=True) / denom
    std = keras.ops.sqrt(var + 1e-4)
    return keras.ops.where(valid_mask, (x - mean) / std, keras.ops.zeros_like(x))


class RerankerFeatureExtractor(_TrainableOnlySerializationMixin, keras.layers.Layer):
    """Computes explicit Stage-2 cross-features and pairwise attention bias indices.

    All lookup tables are stored as non-trainable static tables so they are excluded
    from `.weights.h5` checkpoints and never accumulate optimizer state.
    """

    def __init__(self, item_metadata: dict, vocab_size: int, **kwargs):
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        n = int(vocab_size) + 1
        self._vocab_size_with_pad = n

        lats = np.asarray(item_metadata.get("latitudes", np.zeros(n, dtype=np.float32)), dtype=np.float32)
        lons = np.asarray(item_metadata.get("longitudes", np.zeros(n, dtype=np.float32)), dtype=np.float32)
        pts = _unit_sphere_xyz(lats, lons)
        coord_valid = (lats != 0.0) | (lons != 0.0)
        coord_valid[0] = False

        lon_offsets = np.round(lons * 240.0).astype(np.int32)
        lon_offsets[~coord_valid] = 0
        lon_offsets[0] = 0

        cat_ids = np.asarray(item_metadata.get("category_ids", np.zeros(n, dtype=np.int32)), dtype=np.int32)
        if "multi_category_ids" in item_metadata:
            multi_cat = np.asarray(item_metadata["multi_category_ids"], dtype=np.int32)
        else:
            multi_cat = np.zeros((n, 3), dtype=np.int32)
            multi_cat[:, 0] = cat_ids
        price = np.asarray(item_metadata.get("price_buckets", np.zeros(n, dtype=np.int32)), dtype=np.int32)
        avg_r = np.asarray(item_metadata.get("avg_ratings", np.zeros(n, dtype=np.float32)), dtype=np.float32)
        num_r = np.asarray(item_metadata.get("num_reviews", np.zeros(n, dtype=np.float32)), dtype=np.float32)

        avg_r_norm = np.where(avg_r > 0.0, (avg_r - 3.5) / 1.5, 0.0).astype(np.float32)
        num_r_log = np.where(num_r > 0.0, np.log1p(np.maximum(num_r, 0.0)) / 8.0, 0.0).astype(np.float32)
        avg_r_norm[0] = 0.0
        num_r_log[0] = 0.0

        self._pts = add_static_table(self, "rr_pts", pts, dtype="float32")
        self._coord_valid = add_static_table(self, "rr_coord_valid", coord_valid, dtype="bool")
        self._lon_offset = add_static_table(self, "rr_lon_offset", lon_offsets, dtype="int32")
        self._cat_ids = add_static_table(self, "rr_cat_ids", cat_ids, dtype="int32")
        self._multi_cat = add_static_table(self, "rr_multi_cat", multi_cat, dtype="int32")
        self._price = add_static_table(self, "rr_price", price, dtype="int32")
        self._avg_r_norm = add_static_table(self, "rr_avg_r_norm", avg_r_norm, dtype="float32")
        self._num_r_log = add_static_table(self, "rr_num_r_log", num_r_log, dtype="float32")
        self.built = True

    def call(
        self,
        *,
        cand_ids,
        stage1_scores,
        input_ids,
        timestamps,
        ratings,
        target_timestamps,
        old_ids=None,
        stage1_score_mask=None,
        cand_s1_emb=None,
        hist_s1_emb=None,
        old_s1_emb=None,
        cand_title_emb=None,
        hist_title_emb=None,
    ) -> dict:
        """Compute cross-features ``(B, K, 47)`` and pairwise/temporal index tensors."""
        cand_ids = keras.ops.cast(cand_ids, "int32")           # (B, K)
        input_ids = keras.ops.cast(input_ids, "int32")         # (B, L)
        timestamps = keras.ops.cast(timestamps, "int32")       # (B, L)
        ratings = keras.ops.cast(ratings, "int32")             # (B, L)
        target_ts = keras.ops.cast(target_timestamps, "int32") # (B,)
        s1_raw = keras.ops.cast(stage1_scores, "float32")      # (B, K, 5)
        if stage1_score_mask is not None:
            s1_feat_in = s1_raw * keras.ops.cast(stage1_score_mask, "float32")
        else:
            s1_feat_in = s1_raw

        k_len = keras.ops.shape(cand_ids)[1]
        seq_len = keras.ops.shape(input_ids)[1]
        cand_valid = keras.ops.not_equal(cand_ids, 0)          # (B, K)
        hist_valid = keras.ops.not_equal(input_ids, 0)         # (B, L)
        hist_valid_f = keras.ops.cast(hist_valid, "float32")
        hist_cnt = keras.ops.maximum(keras.ops.sum(hist_valid_f, axis=1, keepdims=True), 1.0)  # (B, 1)

        # Anchor = last valid item in input_ids
        pos = keras.ops.arange(seq_len, dtype="int32")
        last_idx = keras.ops.argmax(
            keras.ops.where(hist_valid, pos, keras.ops.full_like(pos, -1)), axis=1
        )  # (B,)
        gather_idx = keras.ops.expand_dims(last_idx, axis=-1)
        last_id = keras.ops.squeeze(keras.ops.take_along_axis(input_ids, gather_idx, axis=1), axis=1)
        last_ts = keras.ops.squeeze(keras.ops.take_along_axis(timestamps, gather_idx, axis=1), axis=1)

        # ---- 1. Decomposed Stage-1 Retrieval Signals (8 features) ----
        s1_total_feat = keras.ops.sum(s1_feat_in, axis=-1)     # (B, K)
        s1_zscore = _row_zscore(s1_total_feat, cand_valid)     # (B, K)
        ranks = keras.ops.cast(keras.ops.arange(k_len, dtype="int32"), "float32")
        log_rank = keras.ops.broadcast_to(
            keras.ops.expand_dims(keras.ops.log1p(ranks) / 6.0, axis=0),
            keras.ops.shape(cand_ids),
        )
        if stage1_score_mask is not None:
            log_rank = log_rank * keras.ops.squeeze(keras.ops.cast(stage1_score_mask, "float32"), axis=-1)

        # ---- 2. Spatial Pairwise Distances & Multi-Hub Features (9 features) ----
        cand_pts = keras.ops.take(self._pts, cand_ids, axis=0)                 # (B, K, 3)
        cand_cv = keras.ops.take(self._coord_valid, cand_ids, axis=0)          # (B, K)
        hist_pts = keras.ops.take(self._pts, input_ids, axis=0)                # (B, L, 3)
        hist_cv = keras.ops.logical_and(hist_valid, keras.ops.take(self._coord_valid, input_ids, axis=0))

        # (B, K, L) pairwise distance between every candidate and every history visit
        ch_dist = _chord_dist_km(
            keras.ops.expand_dims(cand_pts, axis=2),
            keras.ops.expand_dims(hist_pts, axis=1),
        )
        ch_valid = keras.ops.logical_and(
            keras.ops.expand_dims(cand_cv, axis=2),
            keras.ops.expand_dims(hist_cv, axis=1),
        )
        cand_hist_dist_buckets = _dist_buckets(ch_dist, ch_valid)

        # Distance to last visit
        last_pts = keras.ops.take(self._pts, last_id, axis=0)                  # (B, 3)
        last_cv = keras.ops.take(self._coord_valid, last_id, axis=0)           # (B,)
        d_last_raw = _chord_dist_km(cand_pts, keras.ops.expand_dims(last_pts, axis=1))
        d_last_v = keras.ops.logical_and(cand_cv, keras.ops.expand_dims(last_cv, axis=1))
        d_last = keras.ops.where(d_last_v, d_last_raw, keras.ops.full_like(d_last_raw, 200.0))

        # Recency masks along L (inputs are left-padded, so rightmost entries are newest!)
        steps_from_end = (seq_len - 1) - pos                                   # 0 at rightmost
        is_last5 = keras.ops.expand_dims(keras.ops.less(steps_from_end, 5), axis=0)    # (1, L)
        is_last20 = keras.ops.expand_dims(keras.ops.less(steps_from_end, 20), axis=0)  # (1, L)
        is_5star = keras.ops.greater_equal(ratings, 5)                                 # (B, L)

        d_last5 = _safe_min_dist(ch_dist, keras.ops.logical_and(ch_valid, keras.ops.expand_dims(is_last5, axis=1)))
        d_last20 = _safe_min_dist(ch_dist, keras.ops.logical_and(ch_valid, keras.ops.expand_dims(is_last20, axis=1)))
        d_all50 = _safe_min_dist(ch_dist, ch_valid)
        d_5star = _safe_min_dist(ch_dist, keras.ops.logical_and(ch_valid, keras.ops.expand_dims(is_5star, axis=1)))

        # Distance to pre-window old_ids (fixes old_ids spatial blind spot!)
        if old_ids is not None:
            old_ids_i = keras.ops.cast(old_ids, "int32")                       # (B, P)
            old_pts = keras.ops.take(self._pts, old_ids_i, axis=0)             # (B, P, 3)
            old_cv = keras.ops.logical_and(
                keras.ops.not_equal(old_ids_i, 0),
                keras.ops.take(self._coord_valid, old_ids_i, axis=0),
            )
            co_dist = _chord_dist_km(
                keras.ops.expand_dims(cand_pts, axis=2),
                keras.ops.expand_dims(old_pts, axis=1),
            )
            co_valid = keras.ops.logical_and(
                keras.ops.expand_dims(cand_cv, axis=2),
                keras.ops.expand_dims(old_cv, axis=1),
            )
            d_old = _safe_min_dist(co_dist, co_valid)
        else:
            d_old = keras.ops.full_like(d_all50, 200.0)

        # Candidate <-> Candidate distances (B, K, K) for local density + listwise self-attention
        cc_dist = _chord_dist_km(
            keras.ops.expand_dims(cand_pts, axis=2),
            keras.ops.expand_dims(cand_pts, axis=1),
        )
        eye_k = keras.ops.expand_dims(keras.ops.eye(k_len, dtype="bool"), axis=0)
        cc_valid = keras.ops.logical_and(
            keras.ops.expand_dims(cand_cv, axis=2),
            keras.ops.expand_dims(cand_cv, axis=1),
        )
        cc_other = keras.ops.logical_and(cc_valid, keras.ops.logical_not(eye_k))
        cand_cand_dist_buckets = _dist_buckets(cc_dist, cc_valid)

        k_denom = keras.ops.maximum(keras.ops.cast(k_len - 1, "float32"), 1.0)
        dens_05 = (
            keras.ops.sum(
                keras.ops.cast(keras.ops.logical_and(cc_other, keras.ops.less(cc_dist, 0.5)), "float32"),
                axis=-1,
            )
            / k_denom
        )
        dens_20 = (
            keras.ops.sum(
                keras.ops.cast(keras.ops.logical_and(cc_other, keras.ops.less(cc_dist, 2.0)), "float32"),
                axis=-1,
            )
            / k_denom
        )

        # ---- 3. Category, Taste, Recency & Diurnal Affinity (12 features) ----
        cand_cat = keras.ops.take(self._cat_ids, cand_ids, axis=0)             # (B, K)
        hist_cat = keras.ops.take(self._cat_ids, input_ids, axis=0)            # (B, L)
        cand_mcat = keras.ops.take(self._multi_cat, cand_ids, axis=0)          # (B, K, 3)
        hist_mcat = keras.ops.take(self._multi_cat, input_ids, axis=0)         # (B, L, 3)

        # Primary category match (B, K, L)
        ch_prim = keras.ops.logical_and(
            keras.ops.equal(keras.ops.expand_dims(cand_cat, axis=2), keras.ops.expand_dims(hist_cat, axis=1)),
            keras.ops.logical_and(
                keras.ops.expand_dims(keras.ops.not_equal(cand_cat, 0), axis=2),
                keras.ops.expand_dims(hist_valid, axis=1),
            ),
        )
        # Top-3 multi-category overlap (B, K, L)
        mcat_eq = keras.ops.equal(
            keras.ops.reshape(cand_mcat, (-1, k_len, 1, 3, 1)),
            keras.ops.reshape(hist_mcat, (-1, 1, seq_len, 1, 3)),
        )
        mcat_nz = keras.ops.not_equal(keras.ops.reshape(cand_mcat, (-1, k_len, 1, 3, 1)), 0)
        ch_multi = keras.ops.logical_and(
            keras.ops.any(keras.ops.logical_and(mcat_eq, mcat_nz), axis=(-2, -1)),
            keras.ops.expand_dims(hist_valid, axis=1),
        )
        # Pairwise category match bucket for cross-attention: 0=none, 1=secondary, 2=primary
        cand_hist_cat_match = keras.ops.where(
            ch_prim,
            keras.ops.full(keras.ops.shape(ch_prim), 2, dtype="int32"),
            keras.ops.cast(ch_multi, "int32"),
        )

        # Candidate <-> Candidate same primary category
        cc_same_cat = keras.ops.logical_and(
            keras.ops.equal(keras.ops.expand_dims(cand_cat, axis=2), keras.ops.expand_dims(cand_cat, axis=1)),
            keras.ops.expand_dims(keras.ops.not_equal(cand_cat, 0), axis=2),
        )
        cand_cand_same_cat = keras.ops.cast(cc_same_cat, "int32")
        d_same_cat_topk = _safe_min_dist(cc_dist, keras.ops.logical_and(cc_other, cc_same_cat))

        ch_prim_f = keras.ops.cast(ch_prim, "float32")
        ch_multi_f = keras.ops.cast(ch_multi, "float32")
        last5_mask = keras.ops.logical_and(hist_valid, is_last5)
        last5_cnt = keras.ops.maximum(keras.ops.sum(keras.ops.cast(last5_mask, "float32"), axis=1, keepdims=True), 1.0)
        last5_3d = keras.ops.expand_dims(keras.ops.cast(last5_mask, "float32"), axis=1)

        prim_cnt = keras.ops.sum(ch_prim_f, axis=-1)                           # (B, K)
        prim_frac = prim_cnt / hist_cnt
        prim_last5_cnt = keras.ops.sum(ch_prim_f * last5_3d, axis=-1)
        prim_last5_frac = prim_last5_cnt / last5_cnt
        multi_frac = keras.ops.sum(ch_multi_f, axis=-1) / hist_cnt
        multi_last5_frac = keras.ops.sum(ch_multi_f * last5_3d, axis=-1) / last5_cnt

        # Distance to closest same-primary-category visit in history
        d_same_cat_hist = _safe_min_dist(ch_dist, keras.ops.logical_and(ch_valid, ch_prim))

        # Temporal features (local solar hour/dow for history and target)
        hist_lon_off = keras.ops.take(self._lon_offset, input_ids, axis=0)     # (B, L)
        hist_local_ts = timestamps + hist_lon_off
        hist_hour = keras.ops.mod(keras.ops.floor_divide(hist_local_ts, 3600), 24)
        hist_dow = keras.ops.mod(keras.ops.floor_divide(hist_local_ts, 86400) + 4, 7)

        tgt_lon_off = keras.ops.take(self._lon_offset, last_id, axis=0)        # (B,)
        tgt_local_ts = target_ts + tgt_lon_off
        tgt_hour = keras.ops.mod(keras.ops.floor_divide(tgt_local_ts, 3600), 24)
        tgt_dow = keras.ops.mod(keras.ops.floor_divide(tgt_local_ts, 86400) + 4, 7)
        tgt_delta_valid = keras.ops.logical_and(
            keras.ops.greater(target_ts, 0), keras.ops.greater(last_ts, 0)
        )
        tgt_delta_b = _delta_time_buckets(target_ts - last_ts, tgt_delta_valid)

        # History age relative to target_ts
        hist_age_sec = keras.ops.cast(
            keras.ops.maximum(keras.ops.expand_dims(target_ts, axis=1) - timestamps, 0),
            "float32",
        )  # (B, L)
        hist_age_valid = keras.ops.logical_and(
            hist_valid,
            keras.ops.logical_and(
                keras.ops.greater(keras.ops.expand_dims(target_ts, axis=1), 0),
                keras.ops.greater(timestamps, 0),
            ),
        )
        hist_age_b = _delta_time_buckets(hist_age_sec, hist_age_valid)

        # Circular hour diff between target_hour and each hist_hour (0..12 -> bucket 1..13, 0=pad)
        raw_hdiff = keras.ops.abs(keras.ops.expand_dims(tgt_hour, axis=1) - hist_hour)  # (B, L)
        circ_hdiff = keras.ops.minimum(raw_hdiff, 24 - raw_hdiff)              # (B, L) in 0..12
        hdiff_valid = keras.ops.logical_and(
            hist_valid, keras.ops.expand_dims(keras.ops.greater(target_ts, 0), axis=1)
        )
        hist_hdiff_b = keras.ops.where(hdiff_valid, circ_hdiff + 1, keras.ops.zeros_like(circ_hdiff))
        cand_hist_hour_diff = keras.ops.broadcast_to(
            keras.ops.expand_dims(hist_hdiff_b, axis=1),
            keras.ops.shape(ch_prim),
        )  # (B, K, L)

        # Recency of same primary category (hours since last same-cat visit & steps since)
        age_hours = keras.ops.expand_dims(hist_age_sec / 3600.0, axis=1)       # (B, 1, L)
        min_age_same_cat = _safe_min_dist(
            age_hours,
            keras.ops.logical_and(ch_prim, keras.ops.expand_dims(hist_age_valid, axis=1)),
            fallback_km=8760.0,  # 1 year fallback
        )
        steps_3d = keras.ops.expand_dims(
            keras.ops.expand_dims(keras.ops.cast(steps_from_end, "float32"), axis=0), axis=1
        )
        min_steps_same_cat = _safe_min_dist(steps_3d, ch_prim, fallback_km=float(50)) / 50.0

        # Mean user rating for candidate's primary category
        rat_f = keras.ops.cast(ratings, "float32")
        rat_valid = keras.ops.logical_and(hist_valid, keras.ops.greater(ratings, 0))
        ch_rat_mask = keras.ops.cast(
            keras.ops.logical_and(ch_prim, keras.ops.expand_dims(rat_valid, axis=1)),
            "float32",
        )
        ch_rat_cnt = keras.ops.sum(ch_rat_mask, axis=-1)
        ch_rat_sum = keras.ops.sum(ch_rat_mask * keras.ops.expand_dims(rat_f, axis=1), axis=-1)
        same_cat_mean_rat = keras.ops.where(
            keras.ops.greater(ch_rat_cnt, 0.0),
            (ch_rat_sum / keras.ops.maximum(ch_rat_cnt, 1.0) - 3.5) / 1.5,
            keras.ops.zeros_like(ch_rat_cnt),
        )

        # Price gap: candidate price vs user mean historical price
        cand_price = keras.ops.cast(keras.ops.take(self._price, cand_ids, axis=0), "float32")
        hist_price = keras.ops.cast(keras.ops.take(self._price, input_ids, axis=0), "float32")
        hp_valid = keras.ops.cast(
            keras.ops.logical_and(hist_valid, keras.ops.greater(hist_price, 0.0)), "float32"
        )
        hp_cnt = keras.ops.sum(hp_valid, axis=1, keepdims=True)
        user_mean_price = keras.ops.sum(hist_price * hp_valid, axis=1, keepdims=True) / keras.ops.maximum(hp_cnt, 1.0)
        price_gap_valid = keras.ops.logical_and(
            keras.ops.greater(cand_price, 0.0), keras.ops.greater(hp_cnt, 0.0)
        )
        price_gap = keras.ops.where(
            price_gap_valid, (cand_price - user_mean_price) / 4.0, keras.ops.zeros_like(cand_price)
        )

        # Diurnal category match: fraction of history visits within +/-2h of target_hour matching cand_cat
        near_hour = keras.ops.logical_and(hdiff_valid, keras.ops.less_equal(circ_hdiff, 2))  # (B, L)
        near_hour_cnt = keras.ops.maximum(
            keras.ops.sum(keras.ops.cast(near_hour, "float32"), axis=1, keepdims=True), 1.0
        )
        diurnal_cat_frac = (
            keras.ops.sum(
                keras.ops.cast(
                    keras.ops.logical_and(ch_prim, keras.ops.expand_dims(near_hour, axis=1)),
                    "float32",
                ),
                axis=-1,
            )
            / near_hour_cnt
        )

        # ---- 4. Within-Shortlist Quality & Category Ranking (6 features) ----
        cand_avg_r = keras.ops.take(self._avg_r_norm, cand_ids, axis=0)        # (B, K)
        cand_num_r = keras.ops.take(self._num_r_log, cand_ids, axis=0)         # (B, K)
        avg_r_z = _row_zscore(cand_avg_r, cand_valid)
        num_r_z = _row_zscore(cand_num_r, cand_valid)

        # Within-same-category rank in shortlist (0 = #1 candidate of this category in Top-K)
        idx_k = keras.ops.arange(k_len, dtype="int32")
        higher_rank = keras.ops.expand_dims(
            keras.ops.less(keras.ops.expand_dims(idx_k, axis=0), keras.ops.expand_dims(idx_k, axis=1)),
            axis=0,
        )  # (1, K, K): [i, j] True when j < i (candidate j ranked ahead of candidate i)
        same_cat_rank = (
            keras.ops.sum(
                keras.ops.cast(keras.ops.logical_and(cc_same_cat, higher_rank), "float32"),
                axis=-1,
            )
            / k_denom
        )
        # Within-same-category rating delta
        cc_sc_f = keras.ops.cast(cc_same_cat, "float32")
        sc_cnt = keras.ops.maximum(keras.ops.sum(cc_sc_f, axis=-1), 1.0)
        sc_mean_r = keras.ops.sum(cc_sc_f * keras.ops.expand_dims(cand_avg_r, axis=1), axis=-1) / sc_cnt
        same_cat_r_delta = keras.ops.where(
            keras.ops.not_equal(cand_cat, 0),
            cand_avg_r - sc_mean_r,
            keras.ops.zeros_like(cand_avg_r),
        )

        # ---- 5. Dense Pairwise Candidate x History & Candidate x Candidate Similarities (12 features) ----
        zeros_bk = keras.ops.zeros_like(cand_avg_r)
        zeros_bkl = keras.ops.zeros(keras.ops.shape(ch_prim), dtype="float32")
        zeros_bkk = keras.ops.zeros(keras.ops.shape(cc_same_cat), dtype="float32")
        hist_valid_3d = keras.ops.expand_dims(hist_valid, axis=1)             # (B, 1, L)
        last5_3d_b = keras.ops.expand_dims(last5_mask, axis=1)                # (B, 1, L)
        star5_3d_b = keras.ops.expand_dims(keras.ops.logical_and(hist_valid, is_5star), axis=1)
        last_gather_k = keras.ops.broadcast_to(
            keras.ops.reshape(last_idx, (-1, 1, 1)),
            (keras.ops.shape(cand_ids)[0], k_len, 1),
        )

        if cand_s1_emb is not None and hist_s1_emb is not None:
            cs1 = _l2_norm_fast(cand_s1_emb)                                  # (B, K, D)
            hs1 = _l2_norm_fast(hist_s1_emb)                                  # (B, L, D)
            ch_s1_sim = keras.ops.cast(
                keras.ops.matmul(cs1, keras.ops.transpose(hs1, (0, 2, 1))), "float32"
            )
            ch_s1_sim = keras.ops.where(hist_valid_3d, ch_s1_sim, zeros_bkl)
            s1_last1 = keras.ops.squeeze(
                keras.ops.take_along_axis(ch_s1_sim, last_gather_k, axis=2), axis=2
            )
            s1_max_last5 = _safe_max_sim(ch_s1_sim, last5_3d_b)
            s1_max_5star = _safe_max_sim(ch_s1_sim, star5_3d_b)
            s1_max_all50 = _safe_max_sim(ch_s1_sim, hist_valid_3d)
            s1_mean_all50 = _safe_mean_sim(ch_s1_sim, hist_valid_3d)
            s1_max_z = _row_zscore(s1_max_all50, cand_valid)
            if old_ids is not None and old_s1_emb is not None:
                os1 = _l2_norm_fast(old_s1_emb)                               # (B, P, D)
                co_s1 = keras.ops.cast(
                    keras.ops.matmul(cs1, keras.ops.transpose(os1, (0, 2, 1))), "float32"
                )
                old_v3 = keras.ops.expand_dims(keras.ops.not_equal(keras.ops.cast(old_ids, "int32"), 0), axis=1)
                s1_max_old = _safe_max_sim(co_s1, old_v3)
            else:
                s1_max_old = zeros_bk
            cc_s1_sim = keras.ops.cast(
                keras.ops.matmul(cs1, keras.ops.transpose(cs1, (0, 2, 1))), "float32"
            )
            cc_s1_sim = keras.ops.where(cc_valid, cc_s1_sim, zeros_bkk)
        else:
            ch_s1_sim = zeros_bkl
            cc_s1_sim = zeros_bkk
            s1_last1 = s1_max_last5 = s1_max_5star = s1_max_all50 = s1_mean_all50 = s1_max_old = s1_max_z = zeros_bk

        if cand_title_emb is not None and hist_title_emb is not None:
            ct = _l2_norm_fast(cand_title_emb)                                # (B, K, Dt)
            ht = _l2_norm_fast(hist_title_emb)                                # (B, L, Dt)
            ch_title_sim = keras.ops.cast(
                keras.ops.matmul(ct, keras.ops.transpose(ht, (0, 2, 1))), "float32"
            )
            ch_title_sim = keras.ops.where(hist_valid_3d, ch_title_sim, zeros_bkl)
            t_last1 = keras.ops.squeeze(
                keras.ops.take_along_axis(ch_title_sim, last_gather_k, axis=2), axis=2
            )
            t_max_last5 = _safe_max_sim(ch_title_sim, last5_3d_b)
            t_max_5star = _safe_max_sim(ch_title_sim, star5_3d_b)
            t_max_all50 = _safe_max_sim(ch_title_sim, hist_valid_3d)
            t_max_z = _row_zscore(t_max_all50, cand_valid)
            cc_title_sim = keras.ops.cast(
                keras.ops.matmul(ct, keras.ops.transpose(ct, (0, 2, 1))), "float32"
            )
            cc_title_sim = keras.ops.where(cc_valid, cc_title_sim, zeros_bkk)
        else:
            ch_title_sim = zeros_bkl
            cc_title_sim = zeros_bkk
            t_last1 = t_max_last5 = t_max_5star = t_max_all50 = t_max_z = zeros_bk

        # Assemble 47 dense float32 cross-features: (B, K, 47)
        extra_feats = keras.ops.stack(
            [
                # Stage-1 derived (3; + 5 raw s1_feat_in = 8)
                s1_total_feat / 10.0,
                s1_zscore,
                log_rank,
                # Multi-hub & urban density spatial (9)
                keras.ops.log1p(d_last) / 6.0,
                keras.ops.log1p(d_last5) / 6.0,
                keras.ops.log1p(d_last20) / 6.0,
                keras.ops.log1p(d_all50) / 6.0,
                keras.ops.log1p(d_old) / 6.0,
                keras.ops.log1p(d_5star) / 6.0,
                dens_05,
                dens_20,
                keras.ops.log1p(d_same_cat_topk) / 6.0,
                # Category, taste, recency, diurnal affinity (12)
                keras.ops.log1p(prim_cnt) / 4.0,
                prim_frac,
                keras.ops.log1p(prim_last5_cnt) / 2.0,
                prim_last5_frac,
                multi_frac,
                multi_last5_frac,
                keras.ops.log1p(d_same_cat_hist) / 6.0,
                keras.ops.log1p(min_age_same_cat) / 10.0,
                min_steps_same_cat,
                same_cat_mean_rat,
                price_gap,
                diurnal_cat_frac,
                # Within-shortlist quality & category rank (6)
                cand_avg_r,
                cand_num_r,
                avg_r_z,
                num_r_z,
                same_cat_rank,
                same_cat_r_delta,
                # Dense Stage-1 embedding similarity (7)
                s1_last1,
                s1_max_last5,
                s1_max_5star,
                s1_max_all50,
                s1_mean_all50,
                s1_max_old,
                s1_max_z,
                # Dense MiniLM text/vibe similarity (5, popularity-unbiased!)
                t_last1,
                t_max_last5,
                t_max_5star,
                t_max_all50,
                t_max_z,
            ],
            axis=-1,
        )  # (B, K, 42)
        cross_feats = keras.ops.concatenate([s1_feat_in / 10.0, extra_feats], axis=-1)  # (B, K, 47)
        cross_feats = cross_feats * keras.ops.expand_dims(keras.ops.cast(cand_valid, "float32"), axis=-1)

        return {
            "cross_feats": cross_feats,
            "cand_hist_dist_buckets": cand_hist_dist_buckets,
            "cand_hist_cat_match": cand_hist_cat_match,
            "cand_hist_hour_diff": cand_hist_hour_diff,
            "cand_cand_dist_buckets": cand_cand_dist_buckets,
            "cand_cand_same_cat": cand_cand_same_cat,
            "ch_s1_sim": ch_s1_sim,
            "ch_title_sim": ch_title_sim,
            "cc_s1_sim": cc_s1_sim,
            "cc_title_sim": cc_title_sim,
            "tgt_hour": tgt_hour,
            "tgt_dow": tgt_dow,
            "tgt_delta_b": tgt_delta_b,
            "hist_hour": hist_hour,
            "hist_dow": hist_dow,
            "hist_age_b": hist_age_b,
        }
