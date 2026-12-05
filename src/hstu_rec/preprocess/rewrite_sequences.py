"""Rebuild only the sequence TFRecords for a dataset, reusing all other preprocessing outputs.

Metadata, MiniLM embeddings, geo neighbors, etc. depend only on the item vocabulary, which is
deterministic (sorted surviving IDs after the same k-core filter). So changing sequence options
(``max_sequence_length``, ``train_windows``) only requires re-ingesting reviews and rewriting
``train/val/test`` TFRecords + ``item_probs.npy``, then copying everything else. This runs on CPU
in minutes for NY, versus a full GPU preprocess.

Usage::

    python -m hstu_rec.preprocess.rewrite_sequences CONFIG OUTPUT_DIR REUSE_DIR
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

REGENERATED = {"item_map.parquet", "vocab_size.txt", "item_probs.npy", "val.tfrecord", "test.tfrecord"}


def main(config_path: str | None = None, output_dir: str | None = None, reuse_dir: str | None = None) -> None:
    import pandas as pd

    from hstu_rec.dataset import load_config
    from hstu_rec.preprocess import google_maps as gm
    from hstu_rec.preprocess import tfrecords as tfr

    if config_path is None:
        config_path, output_dir, reuse_dir = sys.argv[1:4]
    config = load_config(config_path)
    out = Path(output_dir)
    reuse = Path(reuse_dir)
    out.mkdir(parents=True, exist_ok=True)

    review_urls, _ = gm.resolve_google_maps_urls(
        states=config.dataset.states,
        review_url=config.dataset.review_url,
        meta_url=config.dataset.meta_url,
    )
    multi_state = len(review_urls) > 1
    u_np, g_np, t_np, r_np, gid_list = gm.load_google_maps_arrays(
        review_urls,
        min_interactions=config.dataset.min_interactions,
        download_cache_dir=Path(tempfile.gettempdir()) / f"gmaps_rewrite_{config.dataset.name}",
        cleanup_downloads=multi_state,
    )
    tfr.write_tfrecords_from_arrays(
        u_np, g_np, t_np, r_np, gid_list,
        max_seq_len=config.model.max_sequence_length,
        output_dir=out,
        num_train_shards=config.dataset.num_train_shards,
        compression=config.dataset.tfrecord_compression,
        train_windows=config.dataset.train_windows,
    )

    # The reused metadata is only valid if the item vocabulary is identical.
    new_map = pd.read_parquet(out / "item_map.parquet")
    old_map = pd.read_parquet(reuse / "item_map.parquet")
    if not new_map.equals(old_map):
        raise RuntimeError(
            f"Item vocabulary changed ({len(old_map):,} -> {len(new_map):,} items); "
            "cannot reuse metadata. Run full preprocessing instead."
        )
    print(f"Item vocabulary identical ({len(new_map):,} items); reusing metadata from {reuse}")

    copied = 0
    for src in reuse.iterdir():
        if src.name in REGENERATED or src.name.startswith("train") or (out / src.name).exists():
            continue
        if src.is_dir():
            shutil.copytree(src, out / src.name)
        else:
            shutil.copy2(src, out / src.name)
        copied += 1
    print(f"Copied {copied} metadata files/dirs into {out}")


if __name__ == "__main__":
    main()
