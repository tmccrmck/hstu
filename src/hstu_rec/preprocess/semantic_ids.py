"""Geographic-aware Residual K-Means Semantic ID tokenizer (OneLoc / TIGER style).

Builds ``L``-level discrete semantic codes ``(c_1, ..., c_L)`` in ``1..K`` (with
``0`` reserved for padding) for every POI from its geographic coordinates and
MiniLM title embeddings. Pure NumPy (zero extra dependencies), runs in ~2s on
NY (158k POIs) and ~30s on all 51 US states (2.88M POIs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _unit_sphere_xyz(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    lats = np.asarray(latitudes, dtype=np.float64) * (np.pi / 180.0)
    lons = np.asarray(longitudes, dtype=np.float64) * (np.pi / 180.0)
    cos_lat = np.cos(lats)
    xyz = np.stack([cos_lat * np.cos(lons), cos_lat * np.sin(lons), np.sin(lats)], axis=-1)
    return xyz.astype(np.float32)


def _randomized_project(X: np.ndarray, out_dim: int, seed: int) -> np.ndarray:
    """Fast randomized PCA projection of ``(N, D)`` -> ``(N, out_dim)`` in float32."""
    n, d = X.shape
    if d <= out_dim:
        return np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    # Fit basis on up to 65,536 subsampled rows so even 2.88M POIs takes <2s
    sample_n = min(n, 65_536)
    idx = rng.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)
    Xs = np.asarray(X[idx], dtype=np.float32)
    omega = rng.standard_normal((d, out_dim + 8)).astype(np.float32)
    Y = Xs @ omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ Xs  # (out_dim+8, d)
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    basis = Vt[:out_dim].T.astype(np.float32)  # (d, out_dim)

    out = np.empty((n, out_dim), dtype=np.float32)
    chunk = 65_536
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        out[s:e] = np.asarray(X[s:e], dtype=np.float32) @ basis
    return out


def _build_feature_matrix(
    item_metadata: dict | None,
    title_embeddings: np.ndarray | None,
    title_dim: int = 64,
    geo_weight: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """Assemble standardized ``[geo_xyz * geo_weight, title_pca]`` matrix of shape ``(V+1, F)``."""
    parts: list[np.ndarray] = []

    if item_metadata is not None and "latitudes" in item_metadata and "longitudes" in item_metadata:
        lats = np.asarray(item_metadata["latitudes"], dtype=np.float32)
        lons = np.asarray(item_metadata["longitudes"], dtype=np.float32)
        valid = (lats != 0.0) | (lons != 0.0)
        xyz = _unit_sphere_xyz(lats, lons)
        if np.any(valid[1:]):
            v_xyz = xyz[1:][valid[1:]]
            mean = v_xyz.mean(axis=0, keepdims=True)
            std = np.maximum(v_xyz.std(axis=0, keepdims=True), 1e-4)
            xyz = ((xyz - mean) / std) * np.float32(geo_weight)
        xyz[~valid] = 0.0
        xyz[0] = 0.0
        parts.append(xyz.astype(np.float32))

    if title_embeddings is not None:
        proj = _randomized_project(title_embeddings, out_dim=title_dim, seed=seed)
        norms = np.linalg.norm(proj, axis=-1, keepdims=True)
        proj = proj / np.maximum(norms, 1e-6)
        proj[0] = 0.0
        parts.append(proj.astype(np.float32))

    if not parts:
        raise ValueError("build_geo_semantic_ids requires latitudes/longitudes and/or title_embeddings.")

    return np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]


def _assign_chunks(X: np.ndarray, centroids: np.ndarray, chunk_size: int = 65_536) -> np.ndarray:
    """Assign each row of ``X`` to its nearest centroid using BLAS GEMM."""
    n = X.shape[0]
    c_sq = np.sum(centroids * centroids, axis=-1)  # (K,)
    codes = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = X[s:e]
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c; ||x||^2 is constant across c
        dists = c_sq[None, :] - 2.0 * (xb @ centroids.T)
        codes[s:e] = np.argmin(dists, axis=-1)
    return codes


def _minibatch_kmeans(
    X: np.ndarray,
    k: int,
    n_iters: int = 30,
    batch_size: int = 16_384,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy mini-batch K-Means with dead-cluster re-seeding."""
    n, d = X.shape
    k_eff = min(k, n)
    rng = np.random.default_rng(seed)

    # K-means++ initialization on a subsample (up to 8,192 points) for fast spread-out seeds
    init_n = min(n, max(8192, k_eff * 16))
    init_idx = rng.choice(n, size=init_n, replace=False) if n > init_n else np.arange(n)
    X_init = X[init_idx]

    centroids = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, len(X_init)))
    centroids[0] = X_init[first]
    min_d2 = np.sum((X_init - centroids[0]) ** 2, axis=-1)
    for c_i in range(1, k_eff):
        total = float(np.sum(min_d2))
        if total <= 1e-12:
            pick = int(rng.integers(0, len(X_init)))
        else:
            probs = min_d2 / total
            pick = int(rng.choice(len(X_init), p=probs))
        centroids[c_i] = X_init[pick]
        d2 = np.sum((X_init - centroids[c_i]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
    if k_eff < k:
        centroids[k_eff:] = centroids[np.arange(k - k_eff) % k_eff]

    counts = np.ones(k, dtype=np.float32)
    bs = min(batch_size, n)
    for _ in range(n_iters):
        b_idx = rng.integers(0, n, size=bs) if n > bs else np.arange(n)
        xb = X[b_idx]
        c_sq = np.sum(centroids * centroids, axis=-1)
        dists = c_sq[None, :] - 2.0 * (xb @ centroids.T)
        labels = np.argmin(dists, axis=-1)

        # Accumulate batch sums per cluster
        sums = np.zeros((k, d), dtype=np.float32)
        np.add.at(sums, labels, xb)
        b_counts = np.bincount(labels, minlength=k).astype(np.float32)

        nonzero = b_counts > 0
        counts[nonzero] += b_counts[nonzero]
        eta = b_counts[nonzero] / counts[nonzero]
        centroids[nonzero] = (
            (1.0 - eta[:, None]) * centroids[nonzero]
            + (sums[nonzero] / np.maximum(b_counts[nonzero, None], 1.0)) * eta[:, None]
        )

        # Re-seed dead clusters to highest-residual points in the batch
        dead = np.where(~nonzero)[0]
        if len(dead) > 0:
            err = np.sum((xb - centroids[labels]) ** 2, axis=-1)
            worst = np.argsort(-err)[: len(dead)]
            n_reseed = min(len(dead), len(worst))
            centroids[dead[:n_reseed]] = xb[worst[:n_reseed]]
            counts[dead[:n_reseed]] = 1.0

    codes = _assign_chunks(X, centroids)
    return codes, centroids


def build_geo_semantic_ids(
    item_metadata: dict | None,
    title_embeddings: np.ndarray | None,
    num_levels: int = 3,
    codebook_size: int = 256,
    geo_weight: float = 2.0,
    title_dim: int = 64,
    n_iters: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build ``int32[V+1, num_levels]`` geographic-aware Residual K-Means Semantic IDs.

    Row 0 is always ``[0, ..., 0]`` (padding); valid POI codes are in ``1..codebook_size``.
    """
    X = _build_feature_matrix(
        item_metadata=item_metadata,
        title_embeddings=title_embeddings,
        title_dim=title_dim,
        geo_weight=geo_weight,
        seed=seed,
    )
    v_plus_1 = X.shape[0]
    codes = np.zeros((v_plus_1, num_levels), dtype=np.int32)
    residual = X[1:].copy()

    utilization: list[float] = []
    for lvl in range(num_levels):
        c, centroids = _minibatch_kmeans(
            residual, k=codebook_size, n_iters=n_iters, seed=seed + lvl * 97
        )
        codes[1:, lvl] = c + 1  # 1-indexed (0 = padding)
        utilization.append(float(len(np.unique(c))) / float(codebook_size))
        residual -= centroids[c]

    # Unique prefix count across valid POIs
    flat_view = np.ascontiguousarray(codes[1:]).view(
        np.dtype((np.void, codes.dtype.itemsize * num_levels))
    )
    unique_tuples = int(len(np.unique(flat_view)))

    # Mean Level-1 geographic spread (km) when coordinates are present
    mean_l1_km = None
    if item_metadata is not None and "latitudes" in item_metadata and "longitudes" in item_metadata:
        lats = np.asarray(item_metadata["latitudes"][1:], dtype=np.float32)
        lons = np.asarray(item_metadata["longitudes"][1:], dtype=np.float32)
        valid = (lats != 0.0) | (lons != 0.0)
        if np.any(valid):
            xyz = _unit_sphere_xyz(lats[valid], lons[valid])
            l1 = codes[1:, 0][valid] - 1
            c_sum = np.zeros((codebook_size, 3), dtype=np.float64)
            np.add.at(c_sum, l1, xyz)
            c_cnt = np.maximum(np.bincount(l1, minlength=codebook_size), 1)[:, None]
            c_mean = (c_sum / c_cnt).astype(np.float32)
            diff = xyz - c_mean[l1]
            dist_km = 6371.0 * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
            mean_l1_km = float(np.mean(dist_km))

    stats: dict[str, object] = {
        "num_items": v_plus_1 - 1,
        "num_levels": num_levels,
        "codebook_size": codebook_size,
        "utilization": utilization,
        "unique_tuples": unique_tuples,
        "mean_l1_spread_km": mean_l1_km,
    }
    return codes, stats


def write_semantic_ids(data_dir: str | Path, codes: np.ndarray) -> Path:
    out_path = Path(data_dir) / "semantic_ids.npy"
    np.save(out_path, np.asarray(codes, dtype=np.int32))
    return out_path


def load_semantic_ids(data_dir: str | Path, vocab_size: int | None = None) -> np.ndarray | None:
    path = Path(data_dir) / "semantic_ids.npy"
    if not path.exists():
        return None
    arr = np.load(path).astype(np.int32)
    if vocab_size is not None and arr.shape[0] != vocab_size + 1:
        return None
    return arr


def load_or_build_semantic_ids(
    data_dir: str | Path,
    item_metadata: dict | None,
    title_embeddings: np.ndarray | None,
    num_levels: int = 3,
    codebook_size: int = 256,
    geo_weight: float = 2.0,
    vocab_size: int | None = None,
) -> np.ndarray:
    """Load cached ``semantic_ids.npy`` if shape matches, else build on-the-fly."""
    cached = load_semantic_ids(data_dir, vocab_size=vocab_size)
    if (
        cached is not None
        and cached.ndim == 2
        and cached.shape[1] == num_levels
        and int(cached.max()) <= codebook_size
    ):
        print(f"Loaded cached semantic IDs from {Path(data_dir) / 'semantic_ids.npy'}: {cached.shape}")
        return cached

    import time
    t0 = time.perf_counter()
    codes, stats = build_geo_semantic_ids(
        item_metadata=item_metadata,
        title_embeddings=title_embeddings,
        num_levels=num_levels,
        codebook_size=codebook_size,
        geo_weight=geo_weight,
    )
    dt = time.perf_counter() - t0
    util_str = ", ".join(f"L{i+1}={u*100:.1f}%" for i, u in enumerate(stats["utilization"]))
    geo_str = (
        f", mean L1 spread={stats['mean_l1_spread_km']:.1f} km"
        if stats["mean_l1_spread_km"] is not None
        else ""
    )
    print(
        f"Built {num_levels}-level Geo Semantic IDs (K={codebook_size}) for "
        f"{stats['num_items']:,} items in {dt:.1f}s: "
        f"util=[{util_str}], unique={stats['unique_tuples']:,}{geo_str}"
    )
    return codes


def _pack_prefix_codes(codes: np.ndarray, depth: int) -> np.ndarray:
    """View ``codes[:, :depth]`` as 1D fixed-width byte keys for fast NumPy grouping."""
    sub = np.ascontiguousarray(codes[:, :depth], dtype=np.int32)
    return sub.view(np.dtype((np.void, sub.dtype.itemsize * depth))).ravel()


def audit_semantic_ids(
    codes: np.ndarray,
    codebook_size: int = 256,
    item_metadata: dict | None = None,
    prev_ids: np.ndarray | None = None,
    next_ids: np.ndarray | None = None,
) -> dict[str, object]:
    """Audit Semantic IDs for collapse, collisions, geographic spread, and next-visit signal.

    Args:
        codes: ``int32[V+1, L]`` array with row 0 reserved for padding and valid codes in ``1..K``.
        codebook_size: Codebook size ``K`` per level.
        item_metadata: Optional metadata dict with ``latitudes`` / ``longitudes``.
        prev_ids: Optional 1D array of last-visited item IDs (e.g. from ``val.tfrecord``).
        next_ids: Optional 1D array of true next-visited item IDs aligned with ``prev_ids``.
    """
    arr = np.asarray(codes, dtype=np.int32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected (V+1, L) semantic IDs with V>=1, got shape {arr.shape}")
    valid_codes = arr[1:]
    n_items, n_levels = valid_codes.shape
    k = int(codebook_size)
    max_entropy = float(np.log2(max(k, 2)))

    # 1. Per-level hard & soft collapse diagnostics
    level_stats: list[dict[str, float | int]] = []
    for lvl in range(n_levels):
        col = valid_codes[:, lvl]
        counts = np.bincount(col, minlength=k + 1)[1 : k + 1]
        active = counts[counts > 0]
        probs = active.astype(np.float64) / float(n_items)
        entropy = float(-np.sum(probs * np.log2(probs))) if len(probs) > 0 else 0.0
        level_stats.append({
            "level": lvl + 1,
            "utilization": float(len(active)) / float(k),
            "entropy_norm": entropy / max_entropy,
            "min": int(active.min()) if len(active) else 0,
            "p50": float(np.percentile(active, 50)) if len(active) else 0.0,
            "p95": float(np.percentile(active, 95)) if len(active) else 0.0,
            "max": int(active.max()) if len(active) else 0,
        })

    # 2. Full-code collision diagnostics
    keys = _pack_prefix_codes(valid_codes, n_levels)
    _, bucket_counts = np.unique(keys, return_counts=True)
    colliding_items = int(bucket_counts[bucket_counts >= 2].sum())
    collision_stats: dict[str, float | int] = {
        "num_items": n_items,
        "unique_tuples": int(len(bucket_counts)),
        "collision_rate": float(colliding_items) / float(n_items),
        "mean_bucket": float(bucket_counts.mean()),
        "p50_bucket": float(np.percentile(bucket_counts, 50)),
        "p95_bucket": float(np.percentile(bucket_counts, 95)),
        "p99_bucket": float(np.percentile(bucket_counts, 99)),
        "max_bucket": int(bucket_counts.max()),
    }

    # 3. Geographic spread by prefix depth (L1 and L1+L2 when coordinates exist)
    geo_spread_km: dict[int, float] = {}
    if item_metadata is not None and "latitudes" in item_metadata and "longitudes" in item_metadata:
        lats = np.asarray(item_metadata["latitudes"][1:], dtype=np.float32)
        lons = np.asarray(item_metadata["longitudes"][1:], dtype=np.float32)
        valid = (lats != 0.0) | (lons != 0.0)
        if np.any(valid):
            xyz = _unit_sphere_xyz(lats[valid], lons[valid])
            for depth in range(1, min(n_levels, 2) + 1):
                pkeys = _pack_prefix_codes(valid_codes[valid], depth)
                _, inv, cnts = np.unique(pkeys, return_inverse=True, return_counts=True)
                c_sum = np.zeros((len(cnts), 3), dtype=np.float64)
                np.add.at(c_sum, inv, xyz)
                c_mean = (c_sum / cnts[:, None]).astype(np.float32)
                diff = xyz - c_mean[inv]
                dist_km = 6371.0 * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
                geo_spread_km[depth] = float(np.mean(dist_km))

    # 4. Recommendation usefulness: next-visit prefix match rate vs random pair baseline
    transition_stats: list[dict[str, float | int]] = []
    if prev_ids is not None and next_ids is not None:
        p_ids = np.asarray(prev_ids, dtype=np.int32)
        n_ids = np.asarray(next_ids, dtype=np.int32)
        ok = (p_ids > 0) & (n_ids > 0) & (p_ids < len(arr)) & (n_ids < len(arr))
        p_ids = p_ids[ok]
        n_ids = n_ids[ok]
        n_pairs = len(p_ids)
        if n_pairs > 0:
            for depth in range(1, n_levels + 1):
                p_codes = arr[p_ids, :depth]
                n_codes = arr[n_ids, :depth]
                match_rate = float(np.mean(np.all(p_codes == n_codes, axis=1)))
                # Exact random-pair match rate: sum_c P(prev=c) * P(next=c)
                p_keys = _pack_prefix_codes(p_codes, depth)
                n_keys = _pack_prefix_codes(n_codes, depth)
                u_p, c_p = np.unique(p_keys, return_counts=True)
                u_n, c_n = np.unique(n_keys, return_counts=True)
                _, idx_p, idx_n = np.intersect1d(u_p, u_n, assume_unique=True, return_indices=True)
                random_rate = float(
                    np.sum(
                        (c_p[idx_p].astype(np.float64) / n_pairs)
                        * (c_n[idx_n].astype(np.float64) / n_pairs)
                    )
                )
                transition_stats.append({
                    "depth": depth,
                    "n_pairs": n_pairs,
                    "match_rate": match_rate,
                    "random_rate": random_rate,
                    "lift": match_rate / max(random_rate, 1e-12),
                })

    return {
        "levels": level_stats,
        "collisions": collision_stats,
        "geo_spread_km": geo_spread_km,
        "transitions": transition_stats,
    }


def load_val_transitions(
    data_dir: str | Path,
    max_examples: int = 50_000,
    compression_type: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(last_input_id, target_id)`` pairs from ``val.tfrecord`` for SID transition audits."""
    import tensorflow as tf  # lazy import

    val_path = Path(data_dir) / "val.tfrecord"
    if not val_path.exists():
        raise FileNotFoundError(f"val.tfrecord not found in {data_dir}")
    # Auto-detect GZIP magic bytes when compression_type not specified
    if not compression_type:
        with open(val_path, "rb") as f:
            if f.read(2) == b"\x1f\x8b":
                compression_type = "GZIP"

    ds = tf.data.TFRecordDataset(str(val_path), compression_type=compression_type)
    prev_list: list[int] = []
    next_list: list[int] = []
    for raw in ds.take(max_examples):
        ex = tf.train.Example()
        ex.ParseFromString(raw.numpy())
        feats = ex.features.feature
        ids = feats["input_ids"].int64_list.value
        tgt = int(feats["target_id"].int64_list.value[0])
        last_id = 0
        for v in reversed(ids):
            if v != 0:
                last_id = int(v)
                break
        if last_id > 0 and tgt > 0:
            prev_list.append(last_id)
            next_list.append(tgt)
    return np.asarray(prev_list, dtype=np.int32), np.asarray(next_list, dtype=np.int32)


def format_semantic_id_audit(report: dict[str, object]) -> str:
    """Format an :func:`audit_semantic_ids` report into a compact human-readable summary."""
    lines: list[str] = []
    col = report["collisions"]
    lines.append(
        f"Semantic ID Audit: {col['num_items']:,} items, {col['unique_tuples']:,} unique codes, "
        f"collision_rate={col['collision_rate']*100:.1f}%, "
        f"bucket[mean={col['mean_bucket']:.2f}, p50={col['p50_bucket']:.0f}, "
        f"p95={col['p95_bucket']:.0f}, p99={col['p99_bucket']:.0f}, max={col['max_bucket']:,}]"
    )
    for lv in report["levels"]:
        lines.append(
            f"  L{lv['level']}: util={lv['utilization']*100:5.1f}%  "
            f"H/log2(K)={lv['entropy_norm']:.3f}  "
            f"cluster_size[min={lv['min']}, p50={lv['p50']:.0f}, p95={lv['p95']:.0f}, max={lv['max']:,}]"
        )
    geo = report.get("geo_spread_km") or {}
    if geo:
        parts = [f"L1..{d}={km:.1f} km" for d, km in sorted(geo.items())]
        lines.append("  Geo spread: " + ", ".join(parts))
    trans = report.get("transitions") or []
    if trans:
        lines.append(f"  Next-visit prefix match ({trans[0]['n_pairs']:,} val transitions):")
        for tr in trans:
            lines.append(
                f"    L1..{tr['depth']}: match={tr['match_rate']*100:5.2f}%  "
                f"random={tr['random_rate']*100:5.2f}%  lift={tr['lift']:6.1f}x"
            )
    return "\n".join(lines)


def main() -> None:
    """CLI to audit Semantic IDs on a preprocessed data directory."""
    import argparse
    from hstu_rec.preprocess.metadata import load_item_metadata, load_title_embeddings

    parser = argparse.ArgumentParser(description="Audit Geo Semantic IDs for collapse, collisions, and next-visit signal")
    parser.add_argument("--data", required=True, help="Preprocessed data directory")
    parser.add_argument("--num-levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--max-val", type=int, default=50_000)
    args = parser.parse_args()

    data = Path(args.data)
    vocab_size = int((data / "vocab_size.txt").read_text().strip())
    meta = load_item_metadata(data) if (data / "item_metadata.npz").exists() else None
    titles = load_title_embeddings(data, as_float16=True) if (data / "item_title_embs.npy").exists() else None
    codes = load_or_build_semantic_ids(
        data,
        item_metadata=meta,
        title_embeddings=titles,
        num_levels=args.num_levels,
        codebook_size=args.codebook_size,
        vocab_size=vocab_size,
    )
    prev_ids = next_ids = None
    if (data / "val.tfrecord").exists() and args.max_val > 0:
        prev_ids, next_ids = load_val_transitions(data, max_examples=args.max_val)
    report = audit_semantic_ids(
        codes,
        codebook_size=args.codebook_size,
        item_metadata=meta,
        prev_ids=prev_ids,
        next_ids=next_ids,
    )
    print(format_semantic_id_audit(report))


if __name__ == "__main__":
    main()
