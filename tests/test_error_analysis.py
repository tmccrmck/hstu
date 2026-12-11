"""Unit tests for error analysis summaries and paired significance comparisons."""
from __future__ import annotations

import numpy as np

from hstu_rec.error_analysis import (
    format_error_analysis,
    paired_compare,
    summarize_error_analysis,
)


def test_summarize_error_analysis_metrics_and_geography():
    # 4 users, vocab 1..6:
    #   items 1,2,3 near NYC (40.75, -73.98, L1=1, cat=1)
    #   items 4,5,6 near LA  (34.05, -118.25, L1=2, cat=2)
    meta = {
        "latitudes": np.array([0.0, 40.75, 40.76, 40.77, 34.05, 34.06, 34.07], dtype=np.float32),
        "longitudes": np.array([0.0, -73.98, -73.98, -73.98, -118.25, -118.25, -118.25], dtype=np.float32),
        "category_ids": np.array([0, 1, 1, 2, 2, 2, 1], dtype=np.int32),
    }
    sids = np.array([[0, 0], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]], dtype=np.int32)
    buckets = np.array([0, 1, 2, 3, 1, 2, 3], dtype=np.int32)

    # User 0: hit (rank 1), NYC -> NYC
    # User 1: miss (rank 20), NYC -> NYC, top-10 includes NYC item 1 (<5 km, right L1, cat matches!)
    # User 2: miss (rank 200), NYC -> LA, top-10 only has NYC items (>25 km, wrong L1)
    # User 3: hit (rank 2), repeat target 4 in input_ids
    input_ids = np.array(
        [[0, 1, 2], [0, 1, 3], [0, 1, 2], [0, 4, 5]], dtype=np.int32
    )
    targets = np.array([2, 2, 5, 4], dtype=np.int32)
    ranks = np.array([1, 20, 200, 2], dtype=np.int32)
    top_k_ids = np.array(
        [[2, 1, 3], [1, 3, 1], [1, 2, 3], [5, 4, 6]], dtype=np.int32
    )
    score_diffs = {
        "cosine": np.array([0.0, 1.5, 2.0, 0.5], dtype=np.float32),
        "item_bias": np.array([0.0, 0.2, -0.1, 0.1], dtype=np.float32),
        "cand_dist_bias": np.array([0.0, -0.1, 5.0, 0.0], dtype=np.float32),
        "total": np.array([0.0, 1.6, 6.9, 0.6], dtype=np.float32),
    }

    summary = summarize_error_analysis(
        targets=targets,
        top_k_ids=top_k_ids,
        ranks=ranks,
        input_ids=input_ids,
        score_diffs=score_diffs,
        item_metadata=meta,
        item_buckets=buckets,
        semantic_ids=sids,
        k=10,
    )
    assert summary["n_users"] == 4
    assert summary["hr@10"] == 0.5
    assert summary["hr@50"] == 0.75
    assert summary["hr@100"] == 0.75
    assert summary["hr@500"] == 1.0
    assert summary["repeat_target_rate"] == 0.5  # user 0 (target 2 in [0,1,2]) & user 3 (target 4 in [0,4,5])

    # Misses: user 1 (local <5km, right L1, cat match) & user 2 (wrong region >25km, wrong L1)
    mm = summary["geography"]["misses_min_dist_top10_to_target"]
    assert abs(mm["within_5km"] - 0.5) < 1e-6
    assert abs(mm["over_25km"] - 0.5) < 1e-6
    assert abs(summary["semantic_id_l1"]["misses_with_right_l1_in_top10"] - 0.5) < 1e-6
    assert abs(summary["geography"]["misses_category_match_in_top10"]["local_misses_under_5km"] - 1.0) < 1e-6
    assert abs(summary["logit_attribution"]["cand_dist_bias"]["mean_miss_top1_minus_target"] - 2.45) < 1e-5

    text = format_error_analysis("test", summary)
    assert "HR@10=0.5000" in text
    assert "Logit attribution on MISSES" in text


def test_paired_compare(tmp_path):
    targets = np.arange(1, 101, dtype=np.int32)
    hit_a = np.zeros(100, dtype=np.uint8)
    hit_b = np.zeros(100, dtype=np.uint8)
    hit_a[:10] = 1
    hit_b[:15] = 1  # b wins on 5 users, loses on 0
    ndcg_a = hit_a.astype(np.float32) * 0.5
    ndcg_b = hit_b.astype(np.float32) * 0.5

    pa = tmp_path / "a.npz"
    pb = tmp_path / "b.npz"
    np.savez_compressed(pa, target_id=targets, hit10=hit_a, ndcg10=ndcg_a)
    np.savez_compressed(pb, target_id=targets, hit10=hit_b, ndcg10=ndcg_b)

    res = paired_compare(pa, pb)
    assert res["n_users"] == 100
    assert abs(res["delta_hr@10"] - 0.05) < 1e-6
    assert res["b_wins_a_loses"] == 5
    assert res["a_wins_b_loses"] == 0
    assert res["z_hr@10"] > 2.0
