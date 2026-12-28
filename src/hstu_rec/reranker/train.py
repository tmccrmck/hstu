"""Training CLI for HSTUStage2Reranker on mined Stage-2 TFRecords."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import keras
import numpy as np


def build_reranker_from_stage1_config(
    config,
    data_dir: str | Path,
    mined_dir: str | Path,
    *,
    stage1_norm_table=None,
    model_dim: int = 128,
    num_heads: int = 4,
    num_cross_layers: int = 2,
    num_listwise_layers: int = 2,
    dropout: float = 0.15,
    stage1_score_dropout: float = 0.15,
    use_cross_attn: bool = True,
    use_listwise_attn: bool = True,
    learning_rate: float = 1e-3,
    train_steps: int | None = None,
    steps_per_execution: int = 1,
    weights_path: str | Path | None = None,
    k_candidates: int = 256,
):
    """Load shared item side-tables + frozen Stage-1 embeddings and construct Stage-2 reranker."""
    from hstu_rec.preprocess.metadata import load_item_metadata, load_title_embeddings
    from hstu_rec.preprocess.semantic_ids import load_or_build_semantic_ids, load_semantic_ids
    from hstu_rec.reranker.model import build_reranker

    data = Path(data_dir)
    mined = Path(mined_dir)
    vocab_size = int((data / "vocab_size.txt").read_text().strip())
    item_metadata = load_item_metadata(data)
    title_embs = load_title_embeddings(data, as_float16=True) if config.model.use_title_embeddings else None

    if stage1_norm_table is None:
        nt_path = mined / "stage1_norm_table.npy"
        if nt_path.exists():
            stage1_norm_table = np.load(nt_path)

    sid_arr = None
    if config.model.use_semantic_ids:
        if weights_path is not None:
            sid_arr = load_semantic_ids(Path(weights_path).parent, vocab_size=vocab_size)
        if sid_arr is None:
            sid_arr = load_semantic_ids(mined, vocab_size=vocab_size)
        if sid_arr is None:
            sid_arr = load_or_build_semantic_ids(
                data_dir=data,
                item_metadata=item_metadata,
                title_embeddings=title_embs,
                num_levels=config.model.semantic_id_levels,
                codebook_size=config.model.semantic_id_codebook_size,
                vocab_size=vocab_size,
            )

    model = build_reranker(
        vocab_size=vocab_size,
        item_metadata=item_metadata,
        stage1_norm_table=stage1_norm_table,
        title_embeddings=title_embs,
        semantic_ids=sid_arr,
        semantic_codebook_size=config.model.semantic_id_codebook_size,
        model_dim=model_dim,
        num_heads=num_heads,
        num_cross_layers=num_cross_layers,
        num_listwise_layers=num_listwise_layers,
        dropout=0.0 if weights_path is not None and train_steps is None else dropout,
        stage1_score_dropout=0.0 if weights_path is not None and train_steps is None else stage1_score_dropout,
        use_cross_attn=use_cross_attn,
        use_listwise_attn=use_listwise_attn,
        learning_rate=learning_rate,
        train_steps=train_steps,
        steps_per_execution=steps_per_execution,
    )
    if weights_path is not None:
        model.ensure_built(
            k_candidates=k_candidates,
            max_seq_len=config.model.max_sequence_length,
            old_len=config.dataset.history_profile_len,
        )
        model.load_weights(weights_path)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HSTUStage2Reranker")
    parser.add_argument("--config", required=True, help="Stage-1 YAML config")
    parser.add_argument("--data", required=True, help="Stage-1 data directory")
    parser.add_argument("--mined", required=True, help="Directory with stage2_train/val.tfrecord")
    parser.add_argument("--model-dir", required=True, help="Output directory for reranker weights")
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--val-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--cross-layers", type=int, default=2)
    parser.add_argument("--listwise-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--s1-dropout", type=float, default=0.15)
    parser.add_argument("--no-cross-attn", action="store_true")
    parser.add_argument("--no-listwise-attn", action="store_true")
    parser.add_argument("--steps-per-execution", type=int, default=10)
    args = parser.parse_args()

    from hstu_rec.dataset import load_config
    from hstu_rec.reranker.mine import make_stage2_dataset

    config = load_config(args.config)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)

    devices = keras.distribution.list_devices()
    if len(devices) > 1:
        keras.distribution.set_distribution(keras.distribution.DataParallel(devices=devices))
        print(f"Stage-2 DataParallel across {len(devices)} devices: {devices}", flush=True)

    mined = Path(args.mined)
    summary_path = mined / "mine_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    steps_per_epoch = args.steps_per_epoch
    if steps_per_epoch is None:
        n_train = summary.get("train", {}).get("written_examples", 250_000)
        steps_per_epoch = max(1, int(n_train) // args.batch_size)
    val_steps = args.val_steps
    if val_steps is None and "val" in summary:
        val_steps = max(1, int(summary["val"]["written_examples"]) // args.batch_size)

    train_steps = steps_per_epoch * args.epochs
    model = build_reranker_from_stage1_config(
        config,
        args.data,
        mined,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_cross_layers=args.cross_layers,
        num_listwise_layers=args.listwise_layers,
        dropout=args.dropout,
        stage1_score_dropout=args.s1_dropout,
        use_cross_attn=not args.no_cross_attn,
        use_listwise_attn=not args.no_listwise_attn,
        learning_rate=args.lr,
        train_steps=train_steps,
        steps_per_execution=args.steps_per_execution,
        k_candidates=args.k,
    )

    model.ensure_built(
        k_candidates=args.k,
        max_seq_len=config.model.max_sequence_length,
        old_len=config.dataset.history_profile_len,
    )

    train_ds = make_stage2_dataset(
        mined / "stage2_train.tfrecord",
        batch_size=args.batch_size,
        k_candidates=args.k,
        max_sequence_length=config.model.max_sequence_length,
        history_profile_len=config.dataset.history_profile_len,
        is_training=True,
    )
    val_ds_base = make_stage2_dataset(
        mined / "stage2_val.tfrecord",
        batch_size=args.batch_size,
        k_candidates=args.k,
        max_sequence_length=config.model.max_sequence_length,
        history_profile_len=config.dataset.history_profile_len,
        is_training=False,
        drop_remainder=len(devices) > 1,
    )
    # Repeat val_ds when validation_steps is explicit so Keras steps_per_execution never hits StopIteration
    val_ds = val_ds_base.repeat() if val_steps is not None else val_ds_base

    os.makedirs(args.model_dir, exist_ok=True)
    weights_path = os.path.join(args.model_dir, "reranker.weights.h5")
    meta_cfg = {
        "k_candidates": args.k,
        "model_dim": args.model_dim,
        "num_heads": args.num_heads,
        "num_cross_layers": args.cross_layers,
        "num_listwise_layers": args.listwise_layers,
        "use_cross_attn": not args.no_cross_attn,
        "use_listwise_attn": not args.no_listwise_attn,
    }
    Path(args.model_dir, "reranker_config.json").write_text(json.dumps(meta_cfg, indent=2))

    # Step-0 parity baseline on val before gradient updates
    s0 = model.evaluate(val_ds, steps=val_steps, return_dict=True, verbose=0)
    print(
        f"Step-0 Stage-1 parity on val: HR@10={s0['hr_at_10']:.4f} NDCG@10={s0['ndcg_at_10']:.4f}",
        flush=True,
    )

    ckpt = keras.callbacks.ModelCheckpoint(
        filepath=weights_path,
        save_best_only=True,
        save_weights_only=True,
        monitor="val_ndcg_at_10",
        mode="max",
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=steps_per_epoch,
        validation_steps=val_steps,
        epochs=args.epochs,
        callbacks=[ckpt],
    )
    print(f"Stage-2 training complete. Best weights: {weights_path}", flush=True)


if __name__ == "__main__":
    main()
