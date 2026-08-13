"""End-to-end FlowCLIP reproduction pipeline: pretrain -> probe -> baselines -> evaluate on
Weeks 2-4, matching the paper's Table II / Table IV structure (scaled to the XS DataZoo subset).

Usage:
    python run.py --data-root ./data/CESNET-QUIC22 --size XS \
        --train-size 200000 --val-size 20000 --test-size 20000
"""
import argparse
import json
import sys

import torch
from torch.utils.data import DataLoader

from _eval_helpers import evaluate_all_methods
from baselines import fit_1nn, fit_xgboost
from config import FlowCLIPConfig
from data import (DomainVocabAndLabels, FlowCLIPDataset, TEST_PERIODS, load_test_week,
                  load_week1_train_val)
from evaluate import format_results_table
from model import DomainTextEncoder, TrafficEncoder
from pretrain import pretrain
from probe import linear_probe, train_supervised_transformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data/CESNET-QUIC22")
    parser.add_argument("--size", default="XS")
    parser.add_argument("--train-size", type=int, default=200_000)
    parser.add_argument("--val-size", type=int, default=20_000)
    parser.add_argument("--test-size", type=int, default=20_000)
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--batch-size", type=int, default=None,
                         help="Override Table I's batch_size=1024. The paper assumes ISP-cluster "
                              "compute; this reproduction runs on a shared 8GB laptop GPU, so a "
                              "smaller batch size is sometimes needed to avoid CUDA OOM.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    cfg = FlowCLIPConfig()
    if args.batch_size is not None:
        print(f"Overriding Table I batch_size={cfg.batch_size} -> {args.batch_size} (GPU memory constraint)")
        cfg.batch_size = args.batch_size

    print(f"Loading Week-1 train/val from CESNET-QUIC22-{args.size} "
          f"(train_size={args.train_size}, val_size={args.val_size})...")
    train_df, val_df, sni_column = load_week1_train_val(
        args.data_root, args.size, args.train_size, args.val_size)
    print(f"train_df: {len(train_df)} rows, val_df: {len(val_df)} rows")

    vocab_labels = DomainVocabAndLabels(
        train_domains=train_df[sni_column].astype(str).tolist(),
        max_components=cfg.domain_max_components,
    )
    n_classes = vocab_labels.n_classes()
    print(f"Built domain vocab: {len(vocab_labels.vocab)} components, {n_classes} classes "
          f"(paper's full-dataset run reports 1,915 - ours will differ, see README)")

    train_ds = FlowCLIPDataset(train_df, sni_column, vocab_labels)
    val_ds = FlowCLIPDataset(val_df, sni_column, vocab_labels, scaler=train_ds.scaler)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    print("\n=== Contrastive pretraining ===")
    traffic_encoder = TrafficEncoder(cfg.packet_limit, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.ffn_dim, cfg.dropout)
    domain_encoder = DomainTextEncoder(len(vocab_labels.vocab), cfg.domain_max_components, cfg.d_model)
    traffic_encoder, domain_encoder, pretrain_history = pretrain(
        traffic_encoder, domain_encoder, train_loader, val_loader, cfg, device)

    print("\n=== Linear probing ===")
    linear_head, _ = linear_probe(traffic_encoder, n_classes, train_loader, val_loader, cfg, device, mlp=False)
    print("\n=== MLP probing (Table IV ablation) ===")
    mlp_head, _ = linear_probe(traffic_encoder, n_classes, train_loader, val_loader, cfg, device, mlp=True)
    print("\n=== Supervised Transformer baseline (Table IV ablation) ===")
    supervised_model, _ = train_supervised_transformer(n_classes, train_loader, val_loader, cfg, device)

    print("\n=== Baselines: 1-NN and XGBoost ===")
    nn_clf, nn_mean, nn_std = fit_1nn(train_ds.features, train_ds.labels)
    xgb_clf = fit_xgboost(train_ds.features, train_ds.labels, val_ds.features, val_ds.labels, n_classes)

    results = {}
    for test_period in TEST_PERIODS:
        print(f"\n=== Evaluating on {test_period} ===")
        test_df, _ = load_test_week(args.data_root, args.size, test_period, args.test_size)
        test_ds = FlowCLIPDataset(test_df, sni_column, vocab_labels, scaler=train_ds.scaler)
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
        results[test_period] = evaluate_all_methods(
            traffic_encoder, linear_head, mlp_head, supervised_model,
            nn_clf, nn_mean, nn_std, xgb_clf, test_loader, test_ds, device)

    print(format_results_table(results))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
