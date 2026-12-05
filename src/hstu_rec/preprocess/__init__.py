from __future__ import annotations

import argparse
from pathlib import Path

from hstu_rec.dataset import load_config
from hstu_rec.preprocess import download as _download
from hstu_rec.preprocess import filter as _filter
from hstu_rec.preprocess import google_maps as _google_maps
from hstu_rec.preprocess import metadata as _metadata
from hstu_rec.preprocess import movielens as _movielens
from hstu_rec.preprocess import tfrecords as _tfrecords


def main(config_path: str | None = None, output_dir: str | None = None) -> None:
    """CLI entry point for the preprocessing stage.

    Supports Amazon Reviews 2023 (``format: amazon_2023``) and MovieLens
    (``format: movielens_1m`` / ``movielens_20m``).
    """
    if config_path is None or output_dir is None:
        parser = argparse.ArgumentParser(description="Preprocess recommender dataset")
        parser.add_argument("--config", required=True, help="Path to YAML config file")
        parser.add_argument("--output", required=True, help="Output directory for TFRecords")
        args = parser.parse_args()
        config_path = args.config
        output_dir = args.output

    config = load_config(config_path)
    fmt = config.dataset.format

    if fmt in {"movielens_1m", "movielens_20m"}:
        extract_dir = _movielens.download_movielens(config.dataset.review_url, output_dir)
        df = _movielens.load_movielens_reviews(
            extract_dir, fmt=fmt, min_interactions=config.dataset.min_interactions
        )
        _tfrecords.write_tfrecords(df, config.model.max_sequence_length, output_dir)
        stats = _movielens.write_movielens_metadata(extract_dir, fmt=fmt, output_dir=output_dir)
        print(
            f"MovieLens metadata matched {stats['matched']}/{stats['vocab_size']} movies "
            f"({stats['num_categories']} primary genres, {stats['num_brands']} genre combos)"
        )
        if config.model.use_title_embeddings:
            tstats = _metadata.write_title_embeddings(output_dir)
            print(
                f"Encoded {tstats['encoded']}/{tstats['vocab_size']} movie titles "
                f"(dim={tstats['emb_dim']})"
            )
    elif fmt == "amazon_2023":
        jsonl_path = _download.download(config.dataset.review_url, output_dir)
        df = _filter.filter_reviews(str(jsonl_path), config.dataset.min_interactions)
        _tfrecords.write_tfrecords(df, config.model.max_sequence_length, output_dir)

        if config.dataset.meta_url:
            meta_path = _download.download(config.dataset.meta_url, output_dir)
            stats = _metadata.write_item_metadata(meta_path, output_dir)
            print(
                f"Metadata matched {stats['matched']}/{stats['vocab_size']} items "
                f"({stats['num_categories']} categories, {stats['num_brands']} brands)"
            )
            if config.model.use_title_embeddings:
                tstats = _metadata.write_title_embeddings(output_dir)
                print(
                    f"Encoded {tstats['encoded']}/{tstats['vocab_size']} item titles "
                    f"(dim={tstats['emb_dim']})"
                )
    elif fmt == "google_maps":
        import tempfile
        review_urls, meta_urls = _google_maps.resolve_google_maps_urls(
            states=config.dataset.states,
            review_url=config.dataset.review_url,
            meta_url=config.dataset.meta_url,
        )
        multi_state = len(review_urls) > 1
        cache_root = Path(tempfile.gettempdir()) / f"gmaps_cache_{config.dataset.name}" if multi_state else output_dir
        u_np, g_np, t_np, r_np, gid_list = _google_maps.load_google_maps_arrays(
            review_urls,
            min_interactions=config.dataset.min_interactions,
            download_cache_dir=cache_root,
            cleanup_downloads=multi_state,
        )
        _tfrecords.write_tfrecords_from_arrays(
            u_np, g_np, t_np, r_np, gid_list,
            max_seq_len=config.model.max_sequence_length,
            output_dir=output_dir,
            num_train_shards=config.dataset.num_train_shards,
            compression=config.dataset.tfrecord_compression,
            train_windows=config.dataset.train_windows,
            history_profile_len=config.dataset.history_profile_len,
        )

        if meta_urls:
            stats = _google_maps.write_google_maps_metadata(
                meta_urls,
                output_dir,
                max_cells=config.dataset.max_geo_cells,
                download_cache_dir=cache_root,
                cleanup_downloads=multi_state,
            )
            print(
                f"Google Maps metadata matched {stats['matched']}/{stats['vocab_size']} places "
                f"({stats['num_categories']} categories, {stats['num_geo_cells']} geo cells)"
            )
            if config.model.use_title_embeddings:
                tstats = _metadata.write_title_embeddings(output_dir)
                print(
                    f"Encoded {tstats['encoded']}/{tstats['vocab_size']} place descriptions "
                    f"(dim={tstats['emb_dim']})"
                )
    else:
        raise ValueError(f"Unsupported dataset format: {fmt}")

    print(f"Preprocessing complete. Output written to {output_dir}")
