# Architecture

## Overview

Spatio-temporal next-place (POI) recommender built on Google's HSTU (Hierarchical Sequential Transduction Units) from [Actions Speak Louder than Words](https://arxiv.org/abs/2402.17152), targeting [UCSD Google Local Data (Google Maps)](https://mcauleylab.ucsd.edu/) from single states up to all 51 US states.

Secondary loaders for Amazon Reviews 2023 (`filter.py`) and MovieLens-1M/20M (`movielens.py`) share the same downstream TFRecord, training, evaluation, and recommendation pipeline.

## Data Pipeline

```
Google Maps state(s) review-*_10.json.gz + meta-*.json.gz
        │
        ▼
  google_maps.py     Stream directly from .json.gz into compact int32/int8 NumPy arrays
                     (~17 B/row; supports states: ["ALL"] for all 51 US states)
                     Vectorized np.bincount iterative k-core filtering
        │
        ▼
  tfrecords.py       NumPy-native np.lexsort((t, u)) → leave-last-out split:
                       test  → seq[:-1]  → target = seq[-1]
                       val   → seq[:-2]  → target = seq[-2]
                       train → single autoregressive sequence per user:
                               input_ids = seq[:-3], target_ids = seq[1:-2]
                     Writes sharded train-000..N.tfrecord, val/test.tfrecord,
                     item_map.parquet, vocab_size.txt, item_probs.npy
        │
        ▼
  google_maps.py +   Extracts category, ~1 km geo cell, price tier, (lat, lon),
  metadata.py        3D unit-sphere KD-tree 64 nearest geo neighbors, MISC tags,
                     and 384-dim float16 all-MiniLM-L6-v2 place description embeddings
        │
        ▼
  TFRecordDataFactory  tf.data pipeline: list_files glob (train-*.tfrecord) → parse
                       → (train: shuffle + repeat + drop_remainder) → batch → prefetch
```

**TFRecord schema:**

| Field        | Type  | Shape       | Notes                                                     |
|--------------|-------|-------------|-----------------------------------------------------------|
| `input_ids`  | int64 | `[seq_len]` | Left-zero-padded POI IDs (`0` = padding, `1..V` = places) |
| `timestamps` | int64 | `[seq_len]` | Left-zero-padded Unix timestamps (seconds, int32-safe)    |
| `ratings`    | int64 | `[seq_len]` | Left-zero-padded star ratings (`0` = missing, `1..5`)     |
| `target_ids` | int64 | `[seq_len]` | Train only: shifted next-item IDs for all-position loss   |
| `target_id`  | int64 | `[1]`       | Val/test only: single leave-last-out next POI             |

## Model (`layers.py`, `losses.py`, `model.py`)

### Input & Item Representations
- **Tied item embedding (`tie_weights=True`):** Overrides upstream RecML's `tie_weights=False` in `TimestampHSTU` to avoid allocating an unused 2× `reverse_embeddings` table.
- **`ItemMetadataEncoder`:** Adds projected category/geo-cell/price embeddings + **12-octave continuous Fourier `(lat, lon)`** features (`float16`, spanning ~40,000 km down to ~100 m) + frozen `float16` **MiniLM place description embeddings** (`"Name — Categories (rating, price). MISC tags. Description"`). Evaluated O(`num_sampled`) during training.
- **Action & periodic time conditioning (input sequence only):** Learned star-rating embeddings (`1★–5★`) + `hour_of_day` (`0..23`) + `day_of_week` (`0..6`) embeddings, masked to zero on padding positions.

### Spatio-Temporal Attention Biases
- **`RelativeBucketedTimeAndPositionBasedBias`:** Log-bucketed pairwise time deltas `(B, L, L)`.
- **`RelativeSpatialDistanceBias`:** Log2-bucketed pairwise Haversine distance `(B, L, L)` between visited places.
- **`TimestampHSTU`:** Subclass of RecML's `HSTU` that fixes three upstream issues: (1) forwards `attention_bias` to each `HSTUBlock`, (2) removes the duplicate pre-block `self.final_norm` call, and (3) sets `tie_weights=True`.

### Training Path (All-Position Causal Sampled Softmax)
- `HSTURecommender.call(training=True)` returns L2-normalized representations at all positions `(B, L, D)`.
- `sampled_softmax_loss` flattens to `(B*L, D)`, masks padding targets (`target == 0`), and computes cosine logits scaled by a **learnable temperature `tau`** (initialized at `0.05`, clamped to `[0.01, 0.2]` in `float32`) over:
  1. The true next POI (index 0)
  2. `num_sampled` statewide uniform negatives (`1..V`, skipping padding `0`)
  3. **Log-Q popularity-corrected in-batch negatives** (rightmost target per sequence, corrected by `-log(p_i * (V - 1))`)
  4. **`num_geo_negatives` hard geo-local negatives** sampled per position from the precomputed 64-NN KD-tree
- **`CandidateDistanceBias`:** Adds two learned 32-bucket Haversine logit curves — distance from the **anchor (last visited) place** and distance from the **causal user prefix centroid** — to both positive and negative logits.
- Compiled with `AdamW(weight_decay=1e-2)`, `CosineDecay` (5% linear warmup → 10% floor), optional `mixed_float16` (HSTU blocks in `float16`, cosine logits/loss in `float32`), and automatic multi-GPU **`DataParallel`** when >1 GPU is visible.

### Eval / Inference Path
- `HSTURecommender.call(training=False)` extracts `LastNonPaddingToken`, projects `l2_norm(user_emb) @ l2_norm(full_embedding_table).T / 0.05`, adds `CandidateDistanceBias` (last-place + full-history user centroid), and masks padding column `0` to `-1e9`.
- `evaluate.py` runs JIT-compiled `model.evaluate()` for full-catalogue **HR@10** and **NDCG@10** (`metrics.py`, backend-agnostic `keras.ops`).

## Known Issues in Upstream RecML (`vendor/RecML/recml/layers/keras/hstu.py`)

Worked around locally in `TimestampHSTU` ([layers.py](file:///Users/trent/Workspace/hstu/src/hstu_rec/layers.py)):
1. **`self.final_norm` called twice (lines 601 and 616)** — pre-block call omitted in `TimestampHSTU`.
2. **`HSTU.call()` does not forward `attention_bias`** — forwarded in `TimestampHSTU`.
3. **`tie_weights=False` hardcoded on `ReversibleEmbedding` (line 527)** — overridden to `tie_weights=True` in `TimestampHSTU`.

## Scaling to All 51 US States (~2.5M POIs, ~250M Reviews)

| Component | Status | Notes |
| --- | --- | --- |
| Multi-state streaming ingestion | Implemented | `states: ["ALL"]` in `configs/gmaps_us.yaml`, ~17 B/row in `int32`/`int8` |
| Sharded TFRecords | Implemented | `write_tfrecords_from_arrays(..., num_train_shards=64)` via `np.lexsort` |
| `float16` frozen metadata tables | Implemented | Halves `title_embs` + Fourier geo VRAM (~1.9 GB at 2.5M POIs) |
| Eval at 2.5M+ POIs | Future work | Replace exact full-vocab matmul with FAISS ANN or geo-radius candidate filtering |
| Model-parallel item embedding (>50M POIs) | Design doc | See [docs/model-parallel-embedding.md](model-parallel-embedding.md) |
