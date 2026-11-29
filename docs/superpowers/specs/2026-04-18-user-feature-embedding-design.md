# Design: User-feature embedding (two-tower-style)

**Status:** future work, not implemented.
**Trigger:** adding user-level signal that doesn't balloon with user count, stays cold-start-friendly, and augments — rather than replaces — the sequence-derived user representation.

## Motivation

The current model derives the user representation purely from the interaction sequence: `LastNonPaddingToken(HSTU(input_ids))`. That's a strong default — cold-start-free, no per-user embedding table, no identity leakage — but it ignores signal that isn't captured by item IDs alone: how active the user is, whether their interest has drifted recently, and what their typical cadence looks like.

Alternative designs:

- **Per-user ID embedding** gives each user a `(model_dim,)` row. Conceptually simple but introduces a second huge table (users ≥ items for most datasets), cold-starts poorly, and couples the model to a closed user set.
- **User-feature embedding (this doc)** embeds *features* of the user rather than the identity. New users with the same feature values get the same embedding, parameter count is fixed regardless of user count, and the sequence tower still carries the bulk of the signal.

This is not "two-tower retrieval" in the serving sense — there is still one joint model with a single forward pass. "Two-tower-style" only refers to producing a user vector from features instead of IDs.

## Non-goals

- **Not a replacement for the sequence tower.** HSTU output still drives most of the ranking. This is conditioning, not substitution.
- **Not retrieval-friendly user caching.** There is no per-user row to look up at serving time; we recompute from features. Trading retrieval cacheability for cold-start robustness is the point.
- **Not demographic modelling.** Amazon Reviews has no demographics. Everything comes from behaviour.

## Feature inventory

### Free from existing TFRecords

Five features derivable from `input_ids` and `timestamps` with no new data source:

| Feature                  | Derivation                                            | Bucketing           |
|--------------------------|-------------------------------------------------------|---------------------|
| `history_length`         | count of non-zero `input_ids`                         | linear (1..L)       |
| `distinct_items`         | cardinality of non-zero `input_ids`                   | linear (1..L)       |
| `active_days`            | (max − min of non-zero `timestamps`) / 86400          | log-spaced          |
| `avg_interval_seconds`   | mean of consecutive diffs over sorted timestamps      | log-spaced          |
| `time_since_last_days`   | (target_timestamp − max non-zero timestamp) / 86400   | log-spaced          |

`time_since_last_days` requires `target_timestamp` in the TFRecord — a schema addition (see below).

### Requires a meta-data join (defer)

Only pursue if the free features validate architecture:

| Feature              | Source                                          | Cost                  |
|----------------------|-------------------------------------------------|-----------------------|
| `top_category_id`    | argmax over category histogram of seen items    | meta join + hist build |
| `avg_price_tier`     | mean price-bucket of seen items                 | meta join             |
| `brand_concentration`| Gini over brand histogram                       | meta join             |

## Architecture

### User tower

Small MLP over per-feature embeddings:

```
feature_1 bucket ─ Embedding(B, f) ─┐
feature_2 bucket ─ Embedding(B, f) ─┤
    ...                              ├─ concat ─ Dense(D, relu) ─ Dense(D) → user_feat_emb (batch, D)
feature_K bucket ─ Embedding(B, f) ─┘
```

For 5 features at `B=32`, `f=16`, `D=128`: ~30k parameters total. Negligible compared to the item table.

### Combination point

| Option             | Mechanism                                                        | Attention-conditioning | Extra params     |
|--------------------|------------------------------------------------------------------|------------------------|------------------|
| A: Prefix token    | Prepend `user_feat_emb` as position 0 of the sequence            | Yes                    | none             |
| B: Post-HSTU add   | `user_emb += user_feat_emb` after `LastNonPaddingToken`          | No                     | none             |
| C: Concat+project  | `Dense(model_dim)(concat([user_emb, user_feat_emb]))`            | No                     | `2 × model_dim²` |
| D: FiLM            | `(1+γ) ⊙ user_emb + β`, `(γ, β) = MLP(user_feat_emb)`            | No                     | `2 × model_dim²` |

**Recommend A (prefix token).** It is the only option where user features condition *what the attention attends to*, not just the final projection. Implementation cost is marginal — prepend one token, strip it before `LastNonPaddingToken`. Sequence length goes from `L` to `L+1`, negligible at `L=50`.

The causal mask needs no change: every position can attend to position 0 under a lower-triangular mask.

### Full forward path (with prefix token)

```
input_ids (B, L)                user_features (B,) ×5
timestamps (B, L)                        │
        │                         UserFeatureTower
        │                                │
        │                       user_feat_emb (B, D)
        ▼                                │
item_embedding(input_ids)  ─── prepend ── concat on axis=1
        │                                │
        ▼
  HSTU blocks — now over L+1 positions, causal mask (auto-extended by padding_mask)
        │
        ▼
  sequence embeddings (B, L+1, D)
        │
        ▼
  strip position 0 → (B, L, D)
        │
        ▼
  LastNonPaddingToken(seq_out[:, 1:, :], input_ids)
        │
        ▼
  user_emb (B, D) ──▶ sampled softmax (train) / emb_table.T projection (eval)
```

The `LastNonPaddingToken` layer already keys off `input_ids` — stripping the prefix token before calling it keeps its semantics intact without changes to the layer itself.

## Data pipeline changes

### TFRecord schema additions

| Field                    | Type  | Shape | Notes                                            |
|--------------------------|-------|-------|--------------------------------------------------|
| `history_length`         | int64 | `[]`  | Bucket index                                     |
| `distinct_items`         | int64 | `[]`  | Bucket index                                     |
| `active_days`            | int64 | `[]`  | Bucket index                                     |
| `avg_interval_seconds`   | int64 | `[]`  | Bucket index                                     |
| `time_since_last_days`   | int64 | `[]`  | Bucket index                                     |
| `target_timestamp`       | int64 | `[]`  | Needed to compute `time_since_last` at write time |

All numeric features are **bucketized at preprocessing time** (bucket boundaries fit once on the training set, saved to `feature_buckets.json` alongside `vocab_size.txt`). The model consumes integer bucket indices, not raw values. This keeps gradient behaviour stable and interpretable.

Reserve bucket index `0` across all features as the **"insufficient data"** bucket (e.g. `avg_interval` is undefined with fewer than 2 interactions).

### Leakage avoidance — the only real trap

Training produces multiple examples per user, each a prefix of their history. Features for the example at position `j` must be computed from data at positions `0..j-1` only. Computing features once per user and reusing them across slices **leaks future information** and will silently inflate training metrics.

The existing `tfrecords.py` walk already iterates per-slice — features should be recomputed inside that walk, not in a separate per-user pass. Per-slice cost is `O(L)` on each of `L-2` training positions, trivial at `L=50`.

Add a preprocessing regression test: for a synthetic 5-interaction user, assert that the feature vector at slice `j=2` is a function only of interactions `0..1`.

## API surface

### Config

```yaml
model:
  # ...existing...
  use_user_features: false    # default off; opt-in
  user_feature_dim: 16         # per-feature embedding dim (f)
  user_feature_buckets: 32     # buckets per feature (B)
```

### New module `src/hstu_rec/user_features.py`

```python
class UserFeatureTower(keras.layers.Layer):
    FEATURES = (
        "history_length",
        "distinct_items",
        "active_days",
        "avg_interval_seconds",
        "time_since_last_days",
    )

    def __init__(self, model_dim, num_buckets=32, feature_dim=16, **kw):
        super().__init__(**kw)
        self.embeddings = {
            name: keras.layers.Embedding(num_buckets, feature_dim, name=f"{name}_emb")
            for name in self.FEATURES
        }
        self.mlp = keras.Sequential([
            keras.layers.Dense(model_dim, activation="relu"),
            keras.layers.Dense(model_dim),
        ])

    def call(self, features):
        parts = [self.embeddings[n](features[n]) for n in self.FEATURES]
        return self.mlp(keras.ops.concatenate(parts, axis=-1))
```

### `_TimestampHSTU` split

To inject pre-computed embeddings (the item embedding + prepended user token), split the current `_TimestampHSTU.call()` into:

- `embed(inputs)` — runs `item_embedding`, scale-by-sqrt-dim, position embedding, dropout. Returns `(B, L, D)`.
- `run_blocks(embeddings, padding_mask, attention_bias, training)` — existing decoder-block loop plus final norm.

The current `call()` becomes `return self.run_blocks(self.embed(inputs), ...)`. The recommender calls `embed()`, prepends the user token, then calls `run_blocks()` with the extended `padding_mask` (leading `True` for the always-present user token).

### Wiring in `HSTURecommender.call()`

Pseudocode, diff from current:

```python
item_emb = self.hstu.embed(input_ids)  # (B, L, D)
if self.user_tower is not None:
    user_token = self.user_tower(inputs)[:, None, :]       # (B, 1, D)
    sequence_emb = keras.ops.concatenate([user_token, item_emb], axis=1)
    user_mask = keras.ops.ones((B, 1), dtype="bool")
    padding_mask = keras.ops.concatenate([user_mask, padding_mask], axis=1)
else:
    sequence_emb = item_emb

seq_out = self.hstu.run_blocks(sequence_emb, padding_mask=padding_mask, ...)
if self.user_tower is not None:
    seq_out = seq_out[:, 1:, :]
user_emb = self.last_token(seq_out, input_ids)
```

## Cold start

- **Zero-history user** (shouldn't happen under 5-core filtering, but for inference completeness): every feature falls into bucket 0 → a learned "new user" embedding emerges naturally.
- **One-interaction user**: `avg_interval` and `active_days` are undefined → bucket 0 (the "insufficient data" bucket). Defined features still carry their real values. Model learns "early-history user" signal without special-casing.

No code branches for cold start.

## Training behaviour

- Sampled softmax is unchanged (item-side; independent of user tower).
- User-tower gradients flow through every downstream position via attention over the prefix token — dense signal.
- Dropout on the prefix token is worth an ablation. Too little → model over-relies on features. Too much → features carry no signal. Start with the same dropout as the rest of the sequence.

## Eval behaviour

Identical to today: full logits via `user_emb @ embedding_table.T`, NDCG@10 / HR@10. The user tower contributes through `user_emb`. No metric-code changes.

## Risks and failure modes

- **Leakage** (above). The bug class that kills this feature silently. Hard constraint: features computed per-slice, regression test in CI.
- **Feature staleness for long-running models.** `time_since_last` is relative to feature-computation time, not inference time. For offline batch eval this is fine; for online serving, compute `time_since_last` at request time rather than reading a stored value.
- **Bucket-boundary miscalibration.** If 80% of users fall in one bucket, the feature contributes nothing. Inspect feature distributions before committing to bucket edges, and re-fit bucket boundaries per dataset (Video Games vs. Books will have very different activity tails).
- **Feature tower capacity.** Overparameterizing the tower relative to dataset size erodes the sequence model's generalization — the tower starts to memorize per-user patterns even though it only sees features. Start with `feature_dim=16`, 2-layer MLP. Scale up only if the sequence loss doesn't improve alongside the combined loss.
- **Architecture entanglement with upstream HSTU.** Prepending a prefix token requires splitting `HSTU.call()`'s embed/run-blocks phases. We already maintain `_TimestampHSTU` as a workaround for an upstream bug; adding a split increases our coupling to upstream internals. If RecML restructures `HSTU.call()`, both workarounds need re-porting. Acceptable, but worth noting.

## Sequencing against other work

Independent of model parallelism (different bottleneck: that's memory-driven, this is signal-driven). Rough order, cheapest first:

1. **Ablation baseline**: add a single learned constant prefix token (no feature tower). Validates the prefix-token plumbing and tells us how much of any win comes from infrastructure vs. signal.
2. **Five free features** via the preprocessing changes above. Primary validation point.
3. **Meta-data-joined features** (category/price/brand) only if step 2 produces a clear and plateauing lift.
4. **Session-aware features** (intra- vs. inter-session) if sequential patterns still look undifferentiated in error analysis.

## What this explicitly does not solve

- **Pre-computable user embeddings for ANN retrieval.** There is no per-user row to cache. If that's needed, add a learned per-user embedding *on top* of the feature tower — but only after the feature approach is validated, to avoid building both at once.
- **Session boundaries.** Features aggregate over the full retained window. Distinguishing "in a session right now" from "last saw them a month ago" better handled by a dedicated session-boundary indicator, orthogonal to this design.
- **Cross-user transfer at cold start.** Two new users with identical aggregate features get identical embeddings. That's the correct behavior (and the source of the cold-start robustness), but it means personalization only emerges as feature values diverge.
