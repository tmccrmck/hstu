from __future__ import annotations

import argparse

from hstu_rec.dataset import load_config
from hstu_rec.preprocess import download as _download
from hstu_rec.preprocess import filter as _filter
from hstu_rec.preprocess import metadata as _metadata
from hstu_rec.preprocess import tfrecords as _tfrecords


def main(config_path: str | None = None, output_dir: str | None = None) -> None:
    """CLI entry point for the preprocessing stage.

    Downloads, filters, writes TFRecords, and optionally processes item metadata.
    """
    if config_path is None or output_dir is None:
        parser = argparse.ArgumentParser(description="Preprocess Amazon Reviews data")
        parser.add_argument("--config", required=True, help="Path to YAML config file")
        parser.add_argument("--output", required=True, help="Output directory for TFRecords")
        args = parser.parse_args()
        config_path = args.config
        output_dir = args.output

    config = load_config(config_path)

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

    print(f"Preprocessing complete. Output written to {output_dir}")
