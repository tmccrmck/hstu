"""Backend-agnostic Keras 3 losses for all-position causal HSTU training."""
from __future__ import annotations

import keras


def l2_normalize(x, eps: float = 1e-6):
    """L2-normalise along the last dimension in float32 (safe under mixed_float16)."""
    x = keras.ops.cast(x, "float32")
    norm = keras.ops.sqrt(keras.ops.sum(keras.ops.square(x), axis=-1, keepdims=True) + eps)
    return x / norm


def _same_user_in_batch_mask(targets, num_sampled: int):
    """``(B*L, num_sampled + B)`` bool mask: True where an in-batch column belongs to the row's own user."""
    batch, seq_len = targets.shape[0], targets.shape[1]
    row_user = keras.ops.reshape(
        keras.ops.repeat(keras.ops.arange(batch, dtype="int32"), seq_len), (-1, 1)
    )  # (N, 1)
    col_user = keras.ops.expand_dims(keras.ops.arange(batch, dtype="int32"), axis=0)  # (1, B)
    same_user = keras.ops.equal(row_user, col_user)  # (N, B)
    uniform_part = keras.ops.zeros((batch * seq_len, num_sampled), dtype="bool")
    return keras.ops.concatenate([uniform_part, same_user], axis=1)


def sampled_softmax_loss(
    emb_table,
    user_emb,
    targets,
    num_sampled: int,
    seed=None,
    temperature: float = 0.05,
    embed_fn=None,
    vocab_size: int | None = None,
    use_in_batch_negatives: bool = False,
    item_probs=None,
    anchor_ids=None,
    cand_dist_bias=None,
    cand_cat_bias=None,
    geo_neighbors=None,
    num_geo_negatives: int = 0,
    geo_loss_weight: float = 0.0,
    item_bias=None,
    mask_same_user_in_batch: bool = False,
):
    """Sampled softmax loss with L2-normalised cosine similarity.

    Supports both single-position ``(batch, model_dim)`` / ``(batch,)`` and
    all-position causal ``(batch, seq_len, model_dim)`` / ``(batch, seq_len)``.
    Positions where ``targets == 0`` (padding) are masked out of the loss.

    Optionally augments uniform negatives with:
      - Log-Q popularity-corrected in-batch negatives (``use_in_batch_negatives``)
      - Precomputed KD-tree hard geo-local negatives (``geo_neighbors``, ``num_geo_negatives``)
      - Last-place + causal user-centroid Haversine logit bias (``cand_dist_bias``)

    ``mask_same_user_in_batch=True`` (all-position training only) masks in-batch column ``b``
    for every position of sequence ``b``: that column is user ``b``'s own most recent target,
    i.e. a *future* visit of the same user for all earlier positions, not a true negative.
    """
    if vocab_size is None:
        vocab_size = keras.ops.shape(emb_table)[0]
    model_dim = keras.ops.shape(user_emb)[-1]

    def _lookup(ids):
        if embed_fn is not None:
            return embed_fn(ids)
        return keras.ops.take(emb_table, ids, axis=0)

    # Flatten leading dims (batch,) or (batch, seq_len) → (N,) in float32
    flat_user = keras.ops.cast(keras.ops.reshape(user_emb, (-1, model_dim)), "float32")
    flat_targets = keras.ops.reshape(targets, (-1,))
    n_pos = keras.ops.shape(flat_targets)[0]
    temp = keras.ops.cast(temperature, "float32")

    # Sample negatives uniformly from real item IDs 1..vocab_size-1 (skip padding 0)
    sampled_ids = keras.random.randint(
        shape=(num_sampled,), minval=1, maxval=vocab_size, dtype="int32", seed=seed
    )

    # True item logits: cosine(user_emb[i], item_emb[targets[i]]) / tau → (N, 1)
    true_emb = l2_normalize(_lookup(flat_targets))
    true_logits = keras.ops.sum(flat_user * true_emb, axis=-1, keepdims=True) / temp

    # Uniformly-sampled negative logits: (N, num_sampled)
    sampled_emb = l2_normalize(_lookup(sampled_ids))
    neg_ids = sampled_ids
    neg_logits = keras.ops.matmul(flat_user, keras.ops.transpose(sampled_emb)) / temp

    if use_in_batch_negatives:
        # Take the rightmost target per sequence (static shape (B,), real under k-core)
        if len(targets.shape) == 2:
            in_batch_ids = targets[:, -1]
        else:
            in_batch_ids = flat_targets
        in_batch_emb = l2_normalize(_lookup(in_batch_ids))
        in_batch_logits = (
            keras.ops.matmul(flat_user, keras.ops.transpose(in_batch_emb)) / temp
        )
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

    accidental_hits = keras.ops.equal(
        keras.ops.expand_dims(neg_ids, axis=0),
        keras.ops.expand_dims(flat_targets, axis=1),
    )
    if use_in_batch_negatives and mask_same_user_in_batch and len(targets.shape) == 2:
        accidental_hits = keras.ops.logical_or(
            accidental_hits, _same_user_in_batch_mask(targets, num_sampled)
        )

    flat_anchors = keras.ops.reshape(anchor_ids, (-1,)) if anchor_ids is not None else None
    seq_ids = anchor_ids if (anchor_ids is not None and len(anchor_ids.shape) == 2) else None
    cpts = cv = user_tables = None
    if item_bias is not None:
        true_logits = true_logits + keras.ops.expand_dims(
            keras.ops.take(item_bias, flat_targets, axis=0), axis=-1
        )
        neg_logits = neg_logits + keras.ops.expand_dims(
            keras.ops.take(item_bias, neg_ids, axis=0), axis=0
        )
    cat_vecs = None
    if cand_cat_bias is not None:
        cat_vecs = cand_cat_bias.precompute_user_vecs(flat_user)
        true_logits = true_logits + cand_cat_bias.score_pairs(flat_targets, cat_vecs)
        neg_logits = neg_logits + cand_cat_bias.score_matrix(neg_ids, cat_vecs)
    if cand_dist_bias is not None and anchor_ids is not None:
        if seq_ids is not None:
            cpts_2d, cv_2d = cand_dist_bias.prefix_centroids(seq_ids)
            cpts = keras.ops.reshape(cpts_2d, (-1, 3))
            cv = keras.ops.reshape(cv_2d, (-1,))
        user_tables = cand_dist_bias.precompute_user_tables(flat_user)
        true_logits = true_logits + cand_dist_bias.score_pairs(
            flat_anchors, flat_targets, cpts=cpts, cv=cv, user_tables=user_tables, seq_ids=seq_ids
        )
        neg_logits = neg_logits + cand_dist_bias.score_matrix(
            flat_anchors, neg_ids, cpts=cpts, cv=cv, user_tables=user_tables, seq_ids=seq_ids
        )

    neg_logits = keras.ops.where(accidental_hits, -1e9, neg_logits)
    logit_parts = [true_logits, neg_logits]

    # Hard geo-local negatives: sample G nearby POIs per position from KD-tree.
    # Two modes:
    #   - geo_loss_weight > 0 (recommended at large vocab): decoupled pure-cosine local
    #     contrastive loss against [true_target, G nearby POIs] with stop_gradient on temp
    #     and NO cand_dist_bias / item_bias gradients, so local hard negatives provide full
    #     representation-learning signal without distorting distance/popularity calibration.
    #   - geo_loss_weight == 0 (legacy): append to global logits with -log((V-1)/k_pool).
    local_geo_loss = None
    if geo_neighbors is not None and num_geo_negatives > 0 and flat_anchors is not None:
        k_pool = keras.ops.shape(geo_neighbors)[1]
        col_idx = keras.random.randint(
            shape=(n_pos, num_geo_negatives), minval=0, maxval=k_pool, dtype="int32", seed=seed
        )
        anchor_nbrs = keras.ops.take(geo_neighbors, flat_anchors, axis=0)  # (N, k_pool)
        geo_neg_ids = keras.ops.take_along_axis(anchor_nbrs, col_idx, axis=1)  # (N, G)
        geo_neg_emb = l2_normalize(_lookup(geo_neg_ids))  # (N, G, D)
        geo_invalid = keras.ops.logical_or(
            keras.ops.equal(geo_neg_ids, 0),
            keras.ops.equal(geo_neg_ids, keras.ops.expand_dims(flat_targets, axis=1)),
        )
        if geo_loss_weight > 0.0:
            local_temp = keras.ops.stop_gradient(temp)
            local_true = (
                keras.ops.sum(flat_user * true_emb, axis=-1, keepdims=True) / local_temp
            )
            geo_cos_logits = (
                keras.ops.sum(keras.ops.expand_dims(flat_user, axis=1) * geo_neg_emb, axis=-1)
                / local_temp
            )
            geo_cos_logits = keras.ops.where(geo_invalid, -1e9, geo_cos_logits)
            local_logits = keras.ops.concatenate([local_true, geo_cos_logits], axis=1)
            local_labels = keras.ops.zeros((n_pos,), dtype="int32")
            local_geo_loss = keras.losses.sparse_categorical_crossentropy(
                local_labels, local_logits, from_logits=True
            )
        else:
            geo_neg_logits = (
                keras.ops.sum(keras.ops.expand_dims(flat_user, axis=1) * geo_neg_emb, axis=-1)
                / temp
            )
            if item_bias is not None:
                geo_neg_logits = geo_neg_logits + keras.ops.take(item_bias, geo_neg_ids, axis=0)
            if cand_cat_bias is not None:
                geo_neg_logits = geo_neg_logits + cand_cat_bias.score_per_pos(geo_neg_ids, cat_vecs)
            if cand_dist_bias is not None:
                geo_neg_logits = geo_neg_logits + cand_dist_bias.score_per_pos(
                    flat_anchors, geo_neg_ids, cpts=cpts, cv=cv, user_tables=user_tables, seq_ids=seq_ids
                )
            # Log-Q importance-sampling correction relative to uniform prior 1/(V-1):
            # each geo draw has q_geo = 1/k_pool, so subtract log((V-1) / k_pool)
            # to avoid biasing nearby POIs downward at full-catalogue eval time.
            num_real = keras.ops.cast(vocab_size - 1, "float32")
            k_pool_f = keras.ops.cast(keras.ops.maximum(k_pool, 1), "float32")
            log_q_geo = keras.ops.log(keras.ops.maximum(num_real / k_pool_f, 1.0))
            geo_neg_logits = geo_neg_logits - log_q_geo
            geo_neg_logits = keras.ops.where(geo_invalid, -1e9, geo_neg_logits)
            logit_parts.append(geo_neg_logits)

    all_logits = keras.ops.concatenate(logit_parts, axis=1)
    labels = keras.ops.zeros((n_pos,), dtype="int32")

    per_pos_loss = keras.losses.sparse_categorical_crossentropy(
        labels, all_logits, from_logits=True
    )
    valid_mask = keras.ops.cast(keras.ops.not_equal(flat_targets, 0), per_pos_loss.dtype)
    denom = keras.ops.maximum(keras.ops.sum(valid_mask), 1.0)
    total_loss = keras.ops.sum(per_pos_loss * valid_mask) / denom
    if local_geo_loss is not None:
        total_loss = total_loss + float(geo_loss_weight) * (
            keras.ops.sum(local_geo_loss * valid_mask) / denom
        )
    return total_loss
