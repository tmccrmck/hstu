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
