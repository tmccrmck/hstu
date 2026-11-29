# HSTU Google Maps POI Recommender

Spatio-temporal next-place (POI) recommender built on Google's [RecML](https://github.com/AI-Hypercomputer/RecML) HSTU architecture (Keras 3 + JAX backend), trained on [UCSD Google Local Data (Google Maps)](https://mcauleylab.ucsd.edu/) from single states up to all 51 US states.

*(Secondary loaders for Amazon Reviews 2023 and MovieLens-1M/20M are also preserved in `src/hstu_rec/preprocess/`.)*

## Key Features
- **Spatio-Temporal HSTU (`layers.py`, `model.py`)**:
  - Pairwise log-bucketed **time-delta** + **Haversine spatial distance** attention biases
  - **Last-place + causal user home-centroid** Haversine candidate logit biases
  - **Time-of-day & day-of-week** periodic embeddings + **star-rating** action embeddings
  - **12-octave continuous Fourier `(lat, lon)`** + category/geo-cell/price + frozen `float16` **MiniLM place description** embeddings (`MISC` atmosphere/occasion tags + ratings + descriptions)
- **Scalable All-Position Causal Training (`losses.py`)**:
  - L2-normalised cosine sampled softmax (`tau = 0.05`) over all non-padding sequence positions
  - **Log-Q popularity-corrected in-batch negatives** + **KD-tree hard geo-local negatives** (64 nearest POIs per venue)
  - Tied item embeddings (`tie_weights=True`) + streaming `int32` multi-state ingestion + NumPy-native sharded TFRecords (`train-*.tfrecord`)

## Quick Start

```bash
uv sync
source .env

# 1. Preprocess (streaming .json.gz → sharded TFRecords + KD-tree geo neighbors + MiniLM embeddings)
uv run preprocess --config configs/gmaps_ny.yaml --output data/gmaps_ny

# 2. Train
uv run train --config configs/gmaps_ny.yaml --data data/gmaps_ny

# 3. Full-catalogue evaluation (HR@10 and NDCG@10)
uv run evaluate --config configs/gmaps_ny.yaml --data data/gmaps_ny --model runs/gmaps_ny/model.weights.h5

# 4. Query top-K next-place recommendations
uv run recommend --config configs/gmaps_ny.yaml --data data/gmaps_ny --model runs/gmaps_ny/model.weights.h5 --items <gmap_id1>,<gmap_id2> --top-k 10
```

## Google Maps Configs

| Config | Scope | Notes |
| --- | --- | --- |
| [configs/gmaps_dc.yaml](configs/gmaps_dc.yaml) | Washington, DC (`5,465` POIs, `26k` users) | Fast ~6 min smoke/ablation run |
| [configs/gmaps_ny.yaml](configs/gmaps_ny.yaml) | New York (`158,378` POIs, `631k` users) | Primary single-state benchmark |
| [configs/gmaps_northeast.yaml](configs/gmaps_northeast.yaml) | 6 Northeast states (`num_train_shards: 16`) | Multi-state stepping stone |
| [configs/gmaps_us.yaml](configs/gmaps_us.yaml) | All 51 US states (`states: ["ALL"]`, `64` shards) | Nationwide ~2.5M POI config |

## Project Layout

```
configs/          YAML configs (Google Maps DC/NY/Northeast/US + Amazon/MovieLens)
src/hstu_rec/
  layers.py       LastNonPaddingToken, ItemMetadataEncoder, RelativeSpatialDistanceBias,
                  CandidateDistanceBias, TimestampHSTU
  losses.py       l2_normalize, sampled_softmax_loss (log-Q in-batch + hard geo negatives)
  model.py        HSTURecommender, build_model()
  metrics.py      Backend-agnostic NDCGAtK and HRAtK Keras metrics
  dataset.py      Config dataclasses, sharded TFRecordDataFactory, parse_tfrecord_fn
  train.py        Training CLI
  evaluate.py     JIT-compiled full-catalogue evaluation CLI
  recommend.py    Top-K inference CLI
  benchmark.py    Synthetic GPU throughput benchmark CLI
  preprocess/
    google_maps.py  Streaming multi-state/51-state loader, MISC enrichment, 3D KD-tree geo neighbors
    tfrecords.py    NumPy-native sharded TFRecord writer + DataFrame writer
    metadata.py     Metadata loader + MiniLM title/description embedding encoder
    download.py     HTTP download + gzip decompression
    filter.py       Amazon Reviews 2023 loader (secondary)
    movielens.py    MovieLens-1M / 20M loader (secondary)
tests/            Fast (default) and slow (@pytest.mark.slow) pytest suites
vendor/RecML/     Google RecML git submodule
```

## Running Tests

```bash
# Fast unit tests (no TF/JAX required)
uv run pytest

# Full suite including TF/Keras/JAX (GPU machine)
uv run pytest -m ""
```

## Kaggle Workflow (2-Stage Preprocess → Multi-GPU Train)

To avoid re-downloading and re-encoding 158k MiniLM place descriptions on every run, preprocessing and training are split into two versioned Kaggle kernels under `kaggle/`:

```bash
# Stage 1 (run once per dataset): preprocess + save artifacts as Kaggle kernel output
kaggle kernels push -p kaggle/gmaps_ny_preprocess

# Stage 2 (iterate freely): mounts Stage 1 output and trains on both T4 GPUs via DataParallel
kaggle kernels push -p kaggle/gmaps_ny_train
```

## Architecture & Scaling
See [docs/architecture.md](docs/architecture.md) for architecture details and scaling notes.
