"""Head-to-head Stage-1 vs Stage-1+Stage-2 evaluation with slices and paired significance test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np


def evaluate_reranker(
    model,
    ds,
    *,
    k_eval: int = 10,
    steps: int | None = None,
    item_buckets=None,
    max_seq_len: int = 50,
    save_per_user_path: str | Path | None = None,
) -> dict:
    """Compare Stage-1 ranking vs Stage-2 reranking on the exact same mined test set.

    Reports exact full-catalog metrics across ALL users (including Stage-1 misses where
    ``target_pos == -1``), plus conditional accuracy within Stage-1 Top-K, length/popularity
    slices, and an exact paired significance test (Stage-2 vs Stage-1).
    """
    from hstu_rec.error_analysis import paired_compare
    from hstu_rec.slices import POPULARITY_NAMES, SliceAccumulator, length_bucket_names, length_buckets

    len_names = length_bucket_names(max_len=max_seq_len)
    s1_acc = SliceAccumulator()
    s2_acc = SliceAccumulator()
    buckets_np = np.asarray(item_buckets, dtype=np.int32) if item_buckets is not None else None

    s1_hits_all, s1_ndcgs_all = [], []
    s2_hits_all, s2_ndcgs_all = [], []
    s1_ranks_all, s2_ranks_all = [], []
    tgt_ids_all, top1_s2_all = [], []
    in_topk_total = 0

    use_jax_jit = keras.backend.backend() == "jax"
    if use_jax_jit:
        import jax

        all_vars = list(model.trainable_variables) + list(model.non_trainable_variables)
        var_values = [v.value for v in all_vars]

        @jax.jit
        def _score_batch(x_in, v_vals):
            with keras.StatelessScope(state_mapping=list(zip(all_vars, v_vals))):
                return model(x_in, training=False)

    for step_idx, (batch_x, batch_y) in enumerate(ds):
        if steps is not None and step_idx >= steps:
            break
        x_np = {k: np.asarray(v) for k, v in batch_x.items()}
        if use_jax_jit:
            s2_logits = np.asarray(_score_batch(x_np, var_values), dtype=np.float32)  # (B, K)
        else:
            s2_logits = np.asarray(model(x_np, training=False), dtype=np.float32)     # (B, K)
        s1_scores = np.asarray(x_np["stage1_scores"], dtype=np.float32)               # (B, K, 5)
        s1_logits = s1_scores.sum(axis=-1)                                            # (B, K)
        cand_ids = np.asarray(x_np["cand_ids"], dtype=np.int32)                       # (B, K)
        input_ids = np.asarray(x_np["input_ids"], dtype=np.int32)                     # (B, L)
        tgt_pos = np.asarray(batch_y, dtype=np.int32)                                 # (B,)

        bs, k_len = s2_logits.shape
        valid_cand = cand_ids > 0
        s1_logits = np.where(valid_cand, s1_logits, -1e9)
        s2_logits = np.where(valid_cand, s2_logits, -1e9)

        def _score_ranks(logits_mat):
            order = np.argsort(-logits_mat, axis=-1)
            ranks = np.full(bs, k_len + 1, dtype=np.int32)
            hits = np.zeros(bs, dtype=np.float64)
            ndcg = np.zeros(bs, dtype=np.float64)
            for i in range(bs):
                tp = int(tgt_pos[i])
                if tp >= 0:
                    r = int(np.flatnonzero(order[i] == tp)[0]) + 1
                    ranks[i] = r
                    if r <= k_eval:
                        hits[i] = 1.0
                        ndcg[i] = 1.0 / np.log2(r + 1.0)
            return ranks, hits, ndcg, order[:, 0]

        s1_r, s1_h, s1_n, _ = _score_ranks(s1_logits)
        s2_r, s2_h, s2_n, s2_top1_pos = _score_ranks(s2_logits)

        in_topk = tgt_pos >= 0
        in_topk_total += int(np.sum(in_topk))
        s1_hits_all.append(s1_h)
        s1_ndcgs_all.append(s1_n)
        s2_hits_all.append(s2_h)
        s2_ndcgs_all.append(s2_n)
        s1_ranks_all.append(s1_r)
        s2_ranks_all.append(s2_r)

        tgt_id_batch = np.where(in_topk, cand_ids[np.arange(bs), np.maximum(tgt_pos, 0)], 0)
        tgt_ids_all.append(tgt_id_batch.astype(np.int32))
        top1_s2_all.append(cand_ids[np.arange(bs), s2_top1_pos].astype(np.int32))

        lb = length_buckets(np.count_nonzero(input_ids, axis=1))
        for b_idx, b_name in len_names.items():
            m = lb == b_idx
            s1_acc.add(b_name, s1_h, s1_n, m)
            s2_acc.add(b_name, s2_h, s2_n, m)
        if buckets_np is not None:
            pb = buckets_np[tgt_id_batch]
            for b_idx, b_name in POPULARITY_NAMES.items():
                m = (pb == b_idx) & in_topk
                s1_acc.add(f"item {b_name} (in-topK)", s1_h, s1_n, m)
                s2_acc.add(f"item {b_name} (in-topK)", s2_h, s2_n, m)

    s1_h_all = np.concatenate(s1_hits_all)
    s1_n_all = np.concatenate(s1_ndcgs_all)
    s2_h_all = np.concatenate(s2_hits_all)
    s2_n_all = np.concatenate(s2_ndcgs_all)
    s1_r_all = np.concatenate(s1_ranks_all)
    s2_r_all = np.concatenate(s2_ranks_all)
    tgt_all = np.concatenate(tgt_ids_all)
    top1_all = np.concatenate(top1_s2_all)
    n_users = len(s1_h_all)

    s1_bundle = {"target_id": tgt_all, "hit10": s1_h_all.astype(np.uint8), "ndcg10": s1_n_all.astype(np.float32), "rank": s1_r_all}
    s2_bundle = {"target_id": tgt_all, "hit10": s2_h_all.astype(np.uint8), "ndcg10": s2_n_all.astype(np.float32), "rank": s2_r_all}
    paired = paired_compare(s1_bundle, s2_bundle)

    if save_per_user_path is not None:
        np.savez_compressed(
            save_per_user_path,
            target_id=tgt_all,
            top1_id=top1_all,
            rank=s2_r_all,
            hit10=s2_h_all.astype(np.uint8),
            ndcg10=s2_n_all.astype(np.float32),
        )

    denom_k = max(in_topk_total, 1)
    return {
        "n_users": n_users,
        "stage1_recall_at_k": in_topk_total / max(n_users, 1),
        "stage1_hr@10": float(s1_h_all.mean()),
        "stage1_ndcg@10": float(s1_n_all.mean()),
        "stage2_hr@10": float(s2_h_all.mean()),
        "stage2_ndcg@10": float(s2_n_all.mean()),
        "cond_stage1_hr@10": float(s1_h_all.sum() / denom_k),
        "cond_stage2_hr@10": float(s2_h_all.sum() / denom_k),
        "paired_vs_stage1": paired,
        "stage1_slices": s1_acc.results(),
        "stage2_slices": s2_acc.results(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage-2 reranker vs Stage-1")
    parser.add_argument("--config", required=True, help="Stage-1 YAML config")
    parser.add_argument("--data", required=True, help="Stage-1 data directory")
    parser.add_argument("--mined", required=True, help="Directory with stage2_test.tfrecord")
    parser.add_argument("--reranker-dir", required=True, help="Directory with reranker.weights.h5 + reranker_config.json")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--save-npz", default=None)
    args = parser.parse_args()

    from hstu_rec.dataset import load_config
    from hstu_rec.reranker.mine import make_stage2_dataset
    from hstu_rec.reranker.train import build_reranker_from_stage1_config
    from hstu_rec.slices import popularity_buckets

    config = load_config(args.config)
    if config.training.mixed_precision:
        keras.mixed_precision.set_global_policy(config.training.mixed_precision)

    rr_dir = Path(args.reranker_dir)
    rr_cfg = json.loads((rr_dir / "reranker_config.json").read_text())
    k_cand = int(rr_cfg["k_candidates"])

    model = build_reranker_from_stage1_config(
        config,
        args.data,
        args.mined,
        model_dim=rr_cfg["model_dim"],
        num_heads=rr_cfg["num_heads"],
        num_cross_layers=rr_cfg["num_cross_layers"],
        num_listwise_layers=rr_cfg["num_listwise_layers"],
        use_cross_attn=rr_cfg["use_cross_attn"],
        use_listwise_attn=rr_cfg["use_listwise_attn"],
        weights_path=rr_dir / "reranker.weights.h5",
        k_candidates=k_cand,
    )

    test_ds = make_stage2_dataset(
        Path(args.mined) / "stage2_test.tfrecord",
        batch_size=args.batch_size,
        k_candidates=k_cand,
        max_sequence_length=config.model.max_sequence_length,
        history_profile_len=config.dataset.history_profile_len,
        is_training=False,
        drop_remainder=False,
    )
    probs_path = Path(args.data) / "item_probs.npy"
    item_buckets = popularity_buckets(np.load(probs_path)) if probs_path.exists() else None

    res = evaluate_reranker(
        model,
        test_ds,
        item_buckets=item_buckets,
        max_seq_len=config.model.max_sequence_length,
        save_per_user_path=args.save_npz,
    )
    print(f"Users evaluated      : {res['n_users']:,}")
    print(f"Stage-1 Recall@{k_cand:<4d} : {res['stage1_recall_at_k']:.4f}")
    print(f"Stage-1 HR@10/NDCG10 : {res['stage1_hr@10']:.4f} / {res['stage1_ndcg@10']:.4f}")
    print(f"Stage-2 HR@10/NDCG10 : {res['stage2_hr@10']:.4f} / {res['stage2_ndcg@10']:.4f}")
    print(f"Paired vs Stage-1    : {json.dumps(res['paired_vs_stage1'])}")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
