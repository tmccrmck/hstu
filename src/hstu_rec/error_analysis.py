"""Error analysis and paired significance testing for spatio-temporal HSTU checkpoints.

Computes exact per-user ranks, Hit@K (10/50/100/500), NDCG@10, geographic error
decomposition (right region vs. wrong region, distance-bucket recall, category match
on local misses), logit-component attribution (cosine vs. item_bias vs. cand_dist_bias)
between Top-1 and true target, val-vs-test distribution comparison, and saves compact
per-user arrays for paired testing across future runs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _haversine_km_np(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized great-circle distance (km) in float64; returns NaN where either point is (0, 0)."""
    lat1 = np.asarray(lat1, dtype=np.float64)
    lon1 = np.asarray(lon1, dtype=np.float64)
    lat2 = np.asarray(lat2, dtype=np.float64)
    lon2 = np.asarray(lon2, dtype=np.float64)
    valid = ((lat1 != 0.0) | (lon1 != 0.0)) & ((lat2 != 0.0) | (lon2 != 0.0))
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    d = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return np.where(valid, d, np.nan)


def _last_nonzero_id(input_ids: np.ndarray) -> np.ndarray:
    """Return the rightmost non-zero item ID per row of ``(N, L)``."""
    n, seq_len = input_ids.shape
    mask = input_ids != 0
    pos = np.where(mask, np.arange(seq_len)[None, :], -1)
    last_idx = np.argmax(pos, axis=1)
    out = input_ids[np.arange(n), last_idx]
    return np.where(np.any(mask, axis=1), out, 0).astype(np.int32)


def summarize_error_analysis(
    *,
    targets: np.ndarray,
    top_k_ids: np.ndarray,
    ranks: np.ndarray,
    input_ids: np.ndarray,
    score_diffs: dict[str, np.ndarray] | None = None,
    item_metadata: dict | None = None,
    item_buckets: np.ndarray | None = None,
    semantic_ids: np.ndarray | None = None,
    k: int = 10,
) -> dict[str, object]:
    """Compute structured error-analysis summary from per-user evaluation arrays."""
    targets = np.asarray(targets, dtype=np.int32)
    top_k_ids = np.asarray(top_k_ids, dtype=np.int32)
    ranks = np.asarray(ranks, dtype=np.int32)
    input_ids = np.asarray(input_ids, dtype=np.int32)
    n = int(len(targets))
    if n == 0:
        raise ValueError("Cannot summarize empty evaluation arrays.")

    hit10 = ranks <= k
    hit_pos = np.where(hit10, 1.0 / np.log2(ranks.astype(np.float64) + 1.0), 0.0)
    miss = ~hit10
    n_miss = int(miss.sum())
    last_ids = _last_nonzero_id(input_ids)
    seq_lens = np.count_nonzero(input_ids, axis=1)
    is_repeat = np.any(input_ids == targets[:, None], axis=1)

    summary: dict[str, object] = {
        "n_users": n,
        "hr@10": float(hit10.mean()),
        "hr@10_se": float(np.sqrt(hit10.mean() * (1.0 - hit10.mean()) / n)),
        "ndcg@10": float(hit_pos.mean()),
        "hr@50": float((ranks <= 50).mean()),
        "hr@100": float((ranks <= 100).mean()),
        "hr@500": float((ranks <= 500).mean()),
        "hr@1000": float((ranks <= 1000).mean()),
        "mrr": float(np.mean(1.0 / np.maximum(ranks, 1))),
        "median_rank": float(np.median(ranks)),
        "median_rank_misses": float(np.median(ranks[miss])) if n_miss else 0.0,
        "p90_rank_misses": float(np.percentile(ranks[miss], 90)) if n_miss else 0.0,
        "repeat_target_rate": float(is_repeat.mean()),
        "hr@10_repeat": float(hit10[is_repeat].mean()) if np.any(is_repeat) else None,
        "hr@10_non_repeat": float(hit10[~is_repeat].mean()) if np.any(~is_repeat) else None,
        "mean_seq_len": float(seq_lens.mean()),
    }

    # Popularity distribution & slice metrics
    if item_buckets is not None:
        pb = np.asarray(item_buckets, dtype=np.int32)[targets]
        pop_summary = {}
        for b_idx, name in ((1, "head"), (2, "torso"), (3, "tail")):
            m = pb == b_idx
            cnt = int(m.sum())
            pop_summary[name] = {
                "n_users": cnt,
                "share": float(cnt / n),
                "hr@10": float(hit10[m].mean()) if cnt else 0.0,
                "hr@100": float((ranks[m] <= 100).mean()) if cnt else 0.0,
                "ndcg@10": float(hit_pos[m].mean()) if cnt else 0.0,
                "median_rank": float(np.median(ranks[m])) if cnt else 0.0,
            }
        summary["popularity"] = pop_summary

    # History-length slice metrics (len 1-19 / 20-49 / 50 capped)
    from hstu_rec.slices import length_bucket_names, length_buckets

    lb = length_buckets(seq_lens)
    len_summary = {}
    for b_idx, lname in length_bucket_names(max_len=input_ids.shape[1]).items():
        m = lb == b_idx
        cnt = int(m.sum())
        len_summary[lname] = {
            "n_users": cnt,
            "share": float(cnt / n),
            "hr@10": float(hit10[m].mean()) if cnt else 0.0,
            "hr@100": float((ranks[m] <= 100).mean()) if cnt else 0.0,
            "ndcg@10": float(hit_pos[m].mean()) if cnt else 0.0,
            "median_rank": float(np.median(ranks[m])) if cnt else 0.0,
        }
    summary["history_length"] = len_summary

    # Geographic diagnostics
    if item_metadata is not None and "latitudes" in item_metadata and "longitudes" in item_metadata:
        lats = np.asarray(item_metadata["latitudes"], dtype=np.float64)
        lons = np.asarray(item_metadata["longitudes"], dtype=np.float64)
        d_last_tgt = _haversine_km_np(lats[last_ids], lons[last_ids], lats[targets], lons[targets])
        d_top1_tgt = _haversine_km_np(
            lats[top_k_ids[:, 0]], lons[top_k_ids[:, 0]], lats[targets], lons[targets]
        )
        # Min distance from any Top-K prediction to true target
        d_topk_tgt = _haversine_km_np(
            lats[top_k_ids], lons[top_k_ids], lats[targets][:, None], lons[targets][:, None]
        )
        with np.errstate(all="ignore"):
            min_d_topk_tgt = np.nanmin(d_topk_tgt, axis=1)

        # Min distance from any history item to true target (chunked for low peak RAM)
        min_d_hist_tgt = np.full(n, np.nan, dtype=np.float64)
        chunk = 16_384
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            h_ids = input_ids[s:e]
            t_ids = targets[s:e]
            dh = _haversine_km_np(lats[h_ids], lons[h_ids], lats[t_ids][:, None], lons[t_ids][:, None])
            dh = np.where(h_ids != 0, dh, np.nan)
            with np.errstate(all="ignore"):
                min_d_hist_tgt[s:e] = np.nanmin(dh, axis=1)

        valid_lt = np.isfinite(d_last_tgt)
        dist_buckets = [
            ("<1 km", 0.0, 1.0),
            ("1-5 km", 1.0, 5.0),
            ("5-25 km", 5.0, 25.0),
            ("25-100 km", 25.0, 100.0),
            (">100 km", 100.0, np.inf),
        ]
        by_last_dist = {}
        for label, lo, hi in dist_buckets:
            m = valid_lt & (d_last_tgt >= lo) & (d_last_tgt < hi)
            cnt = int(m.sum())
            by_last_dist[label] = {
                "n_users": cnt,
                "share": float(cnt / max(int(valid_lt.sum()), 1)),
                "hr@10": float(hit10[m].mean()) if cnt else 0.0,
                "hr@100": float((ranks[m] <= 100).mean()) if cnt else 0.0,
                "median_rank": float(np.median(ranks[m])) if cnt else 0.0,
            }

        valid_ht = np.isfinite(min_d_hist_tgt)
        by_hist_dist = {}
        for label, lo, hi in dist_buckets:
            m = valid_ht & (min_d_hist_tgt >= lo) & (min_d_hist_tgt < hi)
            cnt = int(m.sum())
            by_hist_dist[label] = {
                "n_users": cnt,
                "share": float(cnt / max(int(valid_ht.sum()), 1)),
                "hr@10": float(hit10[m].mean()) if cnt else 0.0,
                "hr@100": float((ranks[m] <= 100).mean()) if cnt else 0.0,
                "median_rank": float(np.median(ranks[m])) if cnt else 0.0,
            }

        miss_geo_valid = miss & np.isfinite(min_d_topk_tgt)
        n_mg = max(int(miss_geo_valid.sum()), 1)
        miss_top1_valid = miss & np.isfinite(d_top1_tgt)

        geo_summary: dict[str, object] = {
            "median_dist_last_to_target_km": float(np.nanmedian(d_last_tgt)) if np.any(valid_lt) else None,
            "median_min_dist_hist_to_target_km": float(np.nanmedian(min_d_hist_tgt)) if np.any(valid_ht) else None,
            "by_last_to_target_dist": by_last_dist,
            "by_min_hist_to_target_dist": by_hist_dist,
            "misses_min_dist_top10_to_target": {
                "median_km": float(np.nanmedian(min_d_topk_tgt[miss_geo_valid])) if np.any(miss_geo_valid) else None,
                "within_1km": float((min_d_topk_tgt[miss_geo_valid] < 1.0).sum() / n_mg),
                "within_5km": float((min_d_topk_tgt[miss_geo_valid] < 5.0).sum() / n_mg),
                "within_25km": float((min_d_topk_tgt[miss_geo_valid] < 25.0).sum() / n_mg),
                "over_25km": float((min_d_topk_tgt[miss_geo_valid] >= 25.0).sum() / n_mg),
            },
            "misses_top1_to_target_median_km": (
                float(np.nanmedian(d_top1_tgt[miss_top1_valid])) if np.any(miss_top1_valid) else None
            ),
        }

        # Category match on right-region misses (<5 km) vs all misses
        if "category_ids" in item_metadata:
            cats = np.asarray(item_metadata["category_ids"], dtype=np.int32)
            tgt_cat = cats[targets]
            topk_cats = cats[top_k_ids]
            any_cat_match = (tgt_cat > 0) & np.any(topk_cats == tgt_cat[:, None], axis=1)
            local_miss = miss_geo_valid & (min_d_topk_tgt < 5.0)
            local_cat_valid = local_miss & (tgt_cat > 0)
            all_miss_cat_valid = miss & (tgt_cat > 0)
            geo_summary["misses_category_match_in_top10"] = {
                "all_misses": (
                    float(any_cat_match[all_miss_cat_valid].mean()) if np.any(all_miss_cat_valid) else None
                ),
                "local_misses_under_5km": (
                    float(any_cat_match[local_cat_valid].mean()) if np.any(local_cat_valid) else None
                ),
            }

        summary["geography"] = geo_summary

    # Semantic ID L1 region diagnostics (right L1 cluster vs wrong L1 cluster on misses)
    if semantic_ids is not None:
        l1 = np.asarray(semantic_ids, dtype=np.int32)[:, 0]
        tgt_l1 = l1[targets]
        last_l1 = l1[last_ids]
        topk_l1 = l1[top_k_ids]
        valid_l1 = tgt_l1 > 0
        same_l1_last = valid_l1 & (last_l1 == tgt_l1)
        same_l1_top10 = valid_l1 & np.any(topk_l1 == tgt_l1[:, None], axis=1)
        miss_l1 = miss & valid_l1
        summary["semantic_id_l1"] = {
            "target_same_l1_as_last": float(same_l1_last[valid_l1].mean()) if np.any(valid_l1) else None,
            "hr@10_same_l1_as_last": float(hit10[same_l1_last].mean()) if np.any(same_l1_last) else None,
            "hr@10_diff_l1_from_last": (
                float(hit10[valid_l1 & ~same_l1_last].mean()) if np.any(valid_l1 & ~same_l1_last) else None
            ),
            "misses_with_right_l1_in_top10": float(same_l1_top10[miss_l1].mean()) if np.any(miss_l1) else None,
            "misses_wrong_l1_all_top10": float((~same_l1_top10[miss_l1]).mean()) if np.any(miss_l1) else None,
        }

    # Logit-component attribution on misses: (top1_component - target_component)
    if score_diffs:
        attr = {}
        for comp_name, diff_arr in score_diffs.items():
            arr = np.asarray(diff_arr, dtype=np.float64)
            attr[comp_name] = {
                "mean_miss_top1_minus_target": float(arr[miss].mean()) if n_miss else 0.0,
                "median_miss_top1_minus_target": float(np.median(arr[miss])) if n_miss else 0.0,
                "frac_miss_top1_beats_target": float((arr[miss] > 0.0).mean()) if n_miss else 0.0,
            }
        summary["logit_attribution"] = attr

    return summary


def format_error_analysis(name: str, summary: dict[str, object]) -> str:
    """Format a :func:`summarize_error_analysis` dict into a readable report."""
    lines = [
        f"================ ERROR ANALYSIS: {name} ================",
        f"Users: {summary['n_users']:,} | HR@10={summary['hr@10']:.4f} (+/-{summary['hr@10_se']:.4f})  "
        f"NDCG@10={summary['ndcg@10']:.4f}  MRR={summary['mrr']:.4f}",
        f"Recall ladder: HR@10={summary['hr@10']:.4f}  HR@50={summary['hr@50']:.4f}  "
        f"HR@100={summary['hr@100']:.4f}  HR@500={summary['hr@500']:.4f}  HR@1000={summary['hr@1000']:.4f}",
        f"Rank: median={summary['median_rank']:.0f} | misses: median={summary['median_rank_misses']:.0f}, "
        f"p90={summary['p90_rank_misses']:.0f}",
        f"Repeat targets (in input_ids): {summary['repeat_target_rate']*100:.2f}% "
        f"(HR@10 repeat={summary['hr@10_repeat'] or 0.0:.4f}, non-repeat={summary['hr@10_non_repeat'] or 0.0:.4f}) "
        f"| mean_seq_len={summary['mean_seq_len']:.1f}",
    ]
    if "popularity" in summary:
        lines.append("Popularity slices:")
        for bname, m in summary["popularity"].items():
            lines.append(
                f"  {bname:<6} share={m['share']*100:5.1f}%  HR@10={m['hr@10']:.4f}  "
                f"HR@100={m['hr@100']:.4f}  NDCG@10={m['ndcg@10']:.4f}  med_rank={m['median_rank']:.0f}"
            )
    if "history_length" in summary:
        lines.append("History-length slices:")
        for lname, m in summary["history_length"].items():
            lines.append(
                f"  {lname:<16} share={m['share']*100:5.1f}%  HR@10={m['hr@10']:.4f}  "
                f"HR@100={m['hr@100']:.4f}  NDCG@10={m['ndcg@10']:.4f}  med_rank={m['median_rank']:.0f}"
            )
    if "geography" in summary:
        g = summary["geography"]
        lines.append(
            f"Geography: median dist(last, target)={g['median_dist_last_to_target_km']:.2f} km, "
            f"median min_dist(hist, target)={g['median_min_dist_hist_to_target_km']:.2f} km"
        )
        lines.append("  By dist(last_item, target):")
        for lbl, m in g["by_last_to_target_dist"].items():
            lines.append(
                f"    {lbl:<9} share={m['share']*100:5.1f}%  HR@10={m['hr@10']:.4f}  "
                f"HR@100={m['hr@100']:.4f}  med_rank={m['median_rank']:.0f}"
            )
        lines.append("  By min_dist(history, target):")
        for lbl, m in g["by_min_hist_to_target_dist"].items():
            lines.append(
                f"    {lbl:<9} share={m['share']*100:5.1f}%  HR@10={m['hr@10']:.4f}  "
                f"HR@100={m['hr@100']:.4f}  med_rank={m['median_rank']:.0f}"
            )
        mm = g["misses_min_dist_top10_to_target"]
        lines.append(
            f"  On MISSES, min_dist(top10, target): median={mm['median_km']:.2f} km | "
            f"<1km={mm['within_1km']*100:.1f}%  <5km={mm['within_5km']*100:.1f}%  "
            f"<25km={mm['within_25km']*100:.1f}%  >=25km={mm['over_25km']*100:.1f}% "
            f"(top1 median={g['misses_top1_to_target_median_km']:.2f} km)"
        )
        if "misses_category_match_in_top10" in g:
            cm = g["misses_category_match_in_top10"]
            all_m = cm["all_misses"] * 100 if cm["all_misses"] is not None else 0.0
            loc_m = cm["local_misses_under_5km"] * 100 if cm["local_misses_under_5km"] is not None else 0.0
            lines.append(
                f"  On MISSES, primary category matched in top10: all={all_m:.1f}%, local(<5km)={loc_m:.1f}%"
            )
    if "semantic_id_l1" in summary:
        s = summary["semantic_id_l1"]
        lines.append(
            f"Semantic ID L1: target same L1 as last={s['target_same_l1_as_last']*100:.1f}% "
            f"(HR@10 same={s['hr@10_same_l1_as_last']:.4f} vs diff={s['hr@10_diff_l1_from_last']:.4f}) | "
            f"MISSES with right L1 in top10={s['misses_with_right_l1_in_top10']*100:.1f}% "
            f"(wrong L1 all top10={s['misses_wrong_l1_all_top10']*100:.1f}%)"
        )
    if "logit_attribution" in summary:
        lines.append("Logit attribution on MISSES (top1_score - target_score):")
        for cname, m in summary["logit_attribution"].items():
            lines.append(
                f"  {cname:<16} mean={m['mean_miss_top1_minus_target']:+6.2f}  "
                f"median={m['median_miss_top1_minus_target']:+6.2f}  "
                f"top1>target={m['frac_miss_top1_beats_target']*100:5.1f}%"
            )
    return "\n".join(lines)


def paired_compare(path_a: str | Path | dict, path_b: str | Path | dict) -> dict[str, float | int]:
    """Run a paired comparison on saved ``per_user_*.npz`` files (or in-memory dicts) from two runs."""
    a = path_a if isinstance(path_a, dict) else np.load(path_a)
    b = path_b if isinstance(path_b, dict) else np.load(path_b)
    if not np.array_equal(a["target_id"], b["target_id"]):
        raise ValueError("Target IDs do not match; cannot run paired comparison on different user orders.")
    ha = a["hit10"].astype(np.float64)
    hb = b["hit10"].astype(np.float64)
    na = a["ndcg10"].astype(np.float64)
    nb = b["ndcg10"].astype(np.float64)
    n = int(len(ha))
    d_hr = hb - ha
    d_ndcg = nb - na
    se_hr = float(np.std(d_hr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    se_ndcg = float(np.std(d_ndcg, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    b_only = int(np.sum((hb > 0.5) & (ha < 0.5)))
    a_only = int(np.sum((ha > 0.5) & (hb < 0.5)))
    return {
        "n_users": n,
        "hr@10_a": float(ha.mean()),
        "hr@10_b": float(hb.mean()),
        "delta_hr@10": float(d_hr.mean()),
        "paired_se_hr@10": se_hr,
        "z_hr@10": float(d_hr.mean() / se_hr) if se_hr > 0 else 0.0,
        "ndcg@10_a": float(na.mean()),
        "ndcg@10_b": float(nb.mean()),
        "delta_ndcg@10": float(d_ndcg.mean()),
        "paired_se_ndcg@10": se_ndcg,
        "z_ndcg@10": float(d_ndcg.mean() / se_ndcg) if se_ndcg > 0 else 0.0,
        "b_wins_a_loses": b_only,
        "a_wins_b_loses": a_only,
    }


def collect_split_predictions(
    model,
    ds,
    *,
    norm_table=None,
    steps: int | None = None,
    k: int = 10,
    chunk_size: int = 262_144,
    exclude_seen: bool = False,
) -> dict[str, object]:
    """Score a split with 0 KB MLIR capture and return per-user ranks, top-K IDs, and logit diffs.

    When ``exclude_seen=True``, masks every item already present in ``input_ids`` (and ``old_ids``
    when present) to ``-1e9`` before computing ``top_k``, exact target rank, and logit attribution.
    """
    import jax
    import jax.numpy as jnp
    import keras
    from hstu_rec.evaluate import _precompute_norm_table_chunked

    if norm_table is None:
        norm_table = _precompute_norm_table_chunked(model, chunk_size=chunk_size)

    all_vars = list(model.trainable_variables) + list(model.non_trainable_variables)
    var_values = [v.value for v in all_vars]
    has_geo = model.cand_dist_bias is not None
    has_cat = getattr(model, "cand_cat_bias", None) is not None
    dist = keras.distribution.distribution()

    def _shard_batch_arr(arr):
        if dist is None:
            return arr
        return keras.distribution.distribute_tensor(arr, dist.get_data_layout(arr.shape))

    @jax.jit
    def score_step(inputs, targets, table, v_vals):
        with keras.StatelessScope(state_mapping=list(zip(all_vars, v_vals))):
            user_emb = model.encode_user(inputs, training=False)
            u = keras.ops.cast(user_emb, table.dtype)
            cos_logits = (
                keras.ops.cast(keras.ops.matmul(u, keras.ops.transpose(table)), "float32")
                / model.temperature
            )
            bias_vec = keras.ops.cast(model.item_bias, "float32")
            logits = cos_logits + keras.ops.expand_dims(bias_vec, axis=0)
            if has_cat:
                logits = logits + keras.ops.cast(model.cand_cat_bias(user_emb), "float32")
            if has_geo:
                geo_logits = keras.ops.cast(
                    model.cand_dist_bias(inputs["input_ids"], user_emb=user_emb), "float32"
                )
                logits = logits + geo_logits
            else:
                geo_logits = None

            bs = keras.ops.shape(logits)[0]
            pad_col = keras.ops.full((bs, 1), -1e9, dtype="float32")
            logits = keras.ops.concatenate([pad_col, logits[:, 1:]], axis=1)
            row_idx = jnp.arange(bs)

            if exclude_seen:
                seen_ids = (
                    jnp.concatenate([inputs["input_ids"], inputs["old_ids"]], axis=1)
                    if "old_ids" in inputs
                    else inputs["input_ids"]
                )
                logits = logits.at[row_idx[:, None], seen_ids].set(-1e9)

            _, top_idx = jax.lax.top_k(logits, k)
            top1_idx = top_idx[:, 0]
            tgt_logit = logits[row_idx, targets]
            rank = jnp.sum(logits > tgt_logit[:, None], axis=1, dtype=jnp.int32) + 1

            cos_diff = cos_logits[row_idx, top1_idx] - cos_logits[row_idx, targets]
            bias_diff = bias_vec[top1_idx] - bias_vec[targets]
            if geo_logits is not None:
                geo_diff = geo_logits[row_idx, top1_idx] - geo_logits[row_idx, targets]
            else:
                geo_diff = jnp.zeros((bs,), dtype=jnp.float32)
            total_diff = logits[row_idx, top1_idx] - tgt_logit
        return top_idx, rank, cos_diff, bias_diff, geo_diff, total_diff

    t_list, topk_list, rank_list, inp_list = [], [], [], []
    cos_list, bias_list, geo_list, tot_list = [], [], [], []
    t_start = time.perf_counter()
    for step_idx, batch in enumerate(ds):
        if steps is not None and step_idx >= steps:
            break
        batch_x, batch_y = batch[0], batch[1]
        x_np = {key: np.asarray(val) for key, val in batch_x.items()}
        y_np = np.asarray(batch_y, dtype=np.int32)
        x_dev = {key: _shard_batch_arr(val) for key, val in x_np.items()}
        y_dev = _shard_batch_arr(y_np)
        top_idx, rank, cd, bd, gd, td = score_step(x_dev, y_dev, norm_table, var_values)
        t_list.append(y_np)
        topk_list.append(np.asarray(top_idx, dtype=np.int32))
        rank_list.append(np.asarray(rank, dtype=np.int32))
        inp_list.append(x_np["input_ids"].astype(np.int32))
        cos_list.append(np.asarray(cd, dtype=np.float32))
        bias_list.append(np.asarray(bd, dtype=np.float32))
        geo_list.append(np.asarray(gd, dtype=np.float32))
        tot_list.append(np.asarray(td, dtype=np.float32))
        if (step_idx + 1) % 250 == 0:
            print(
                f"  error_analysis progress: {sum(len(a) for a in t_list):,} users "
                f"({step_idx + 1} batches, {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

    return {
        "targets": np.concatenate(t_list, axis=0),
        "top_k_ids": np.concatenate(topk_list, axis=0),
        "ranks": np.concatenate(rank_list, axis=0),
        "input_ids": np.concatenate(inp_list, axis=0),
        "score_diffs": {
            "cosine": np.concatenate(cos_list, axis=0),
            "item_bias": np.concatenate(bias_list, axis=0),
            "cand_dist_bias": np.concatenate(geo_list, axis=0),
            "total": np.concatenate(tot_list, axis=0),
        },
        "norm_table": norm_table,
    }


def main(
    config_path: str | None = None,
    data_dir: str | None = None,
    model_path: str | None = None,
    output_dir: str | None = None,
    max_test_users: int = 250_000,
    max_val_users: int = 32_000,
    exclude_seen: bool = False,
) -> None:
    if any(a is None for a in (config_path, data_dir, model_path, output_dir)):
        parser = argparse.ArgumentParser(description="Run HSTU error analysis on val and test splits")
        parser.add_argument("--config", required=True)
        parser.add_argument("--data", required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--max-test-users", type=int, default=250_000)
        parser.add_argument("--max-val-users", type=int, default=32_000)
        parser.add_argument(
            "--exclude-seen",
            action="store_true",
            help="Mask input_ids (+ old_ids) before ranking and error attribution",
        )
        args = parser.parse_args()
        config_path = args.config
        data_dir = args.data
        model_path = args.model
        output_dir = args.out
        max_test_users = args.max_test_users
        max_val_users = args.max_val_users
        exclude_seen = args.exclude_seen

    import keras
    from hstu_rec.dataset import load_config, make_data_factory
    from hstu_rec.model import build_model_from_config
    from hstu_rec.preprocess.metadata import load_item_metadata
    from hstu_rec.preprocess.semantic_ids import load_semantic_ids
    from hstu_rec.slices import popularity_buckets
    from hstu_rec.train import setup_distribution

    config = load_config(config_path)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)
    num_devices = setup_distribution(config)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(data_dir)

    model = build_model_from_config(config, data_dir, for_eval=True, weights_path=model_path)
    meta = load_item_metadata(data_dir) if (data / "item_metadata.npz").exists() else None
    item_buckets = (
        popularity_buckets(np.load(data / "item_probs.npy"))
        if (data / "item_probs.npy").exists()
        else None
    )
    sids = load_semantic_ids(Path(model_path).parent, vocab_size=model._vocab_size)
    if sids is None and model.meta_encoder is not None and getattr(model.meta_encoder, "_has_sem", False):
        sids = np.asarray(model.meta_encoder._sem_ids.value, dtype=np.int32)

    reports: dict[str, dict] = {}
    norm_table = None
    for split, max_users in (("val", max_val_users), ("test", max_test_users)):
        if max_users <= 0:
            continue
        t0 = time.perf_counter()
        factory = make_data_factory(config, data_dir, split)
        if num_devices > 1:
            factory.drop_remainder = True
        steps = max(1, max_users // factory.batch_size)
        preds = collect_split_predictions(
            model, factory.make(), norm_table=norm_table, steps=steps, exclude_seen=exclude_seen
        )
        norm_table = preds["norm_table"]
        dt = time.perf_counter() - t0
        summary = summarize_error_analysis(
            targets=preds["targets"],
            top_k_ids=preds["top_k_ids"],
            ranks=preds["ranks"],
            input_ids=preds["input_ids"],
            score_diffs=preds["score_diffs"],
            item_metadata=meta,
            item_buckets=item_buckets,
            semantic_ids=sids,
        )
        summary["eval_seconds"] = round(dt, 1)
        summary["exclude_seen"] = bool(exclude_seen)
        reports[split] = summary
        tag = f"{split}, exclude_seen={exclude_seen}, {dt:.1f}s"
        print(format_error_analysis(tag, summary), flush=True)

        # Save compact per-user results for future paired significance tests
        ranks = preds["ranks"]
        hit10 = (ranks <= 10).astype(np.uint8)
        ndcg10 = np.where(ranks <= 10, 1.0 / np.log2(ranks.astype(np.float32) + 1.0), 0.0).astype(np.float32)
        suffix = "_no_seen" if exclude_seen else ""
        npz_path = out / f"per_user_{split}{suffix}.npz"
        np.savez_compressed(
            npz_path,
            target_id=preds["targets"],
            top1_id=preds["top_k_ids"][:, 0],
            rank=ranks,
            hit10=hit10,
            ndcg10=ndcg10,
        )
        print(f"Saved per-user {split} results to {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    json_path = out / "error_analysis.json"
    json_path.write_text(json.dumps(reports, indent=2))
    print(f"Saved full error analysis JSON to {json_path}", flush=True)


if __name__ == "__main__":
    main()
