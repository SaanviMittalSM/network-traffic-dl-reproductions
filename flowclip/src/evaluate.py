"""Metrics and results-table formatting, matching the paper's Table II / IV reporting."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


@torch.no_grad()
def predict_probe(probe_or_model, forward_fn, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Runs a trained probe/model over a dataloader, returns (y_true, y_pred) numpy arrays."""
    probe_or_model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = forward_fn(probe_or_model, batch, device)
        y_pred.append(logits.argmax(dim=-1).cpu().numpy())
        y_true.append(batch["label"].numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def format_results_table(results: dict) -> str:
    """results: {week_or_split_name: {method_name: {accuracy, weighted_f1, macro_f1}}}"""
    lines = []
    for split_name, methods in results.items():
        lines.append(f"\n=== {split_name} ===")
        lines.append(f"{'Method':<30} {'Acc':>8} {'W-F1':>8} {'M-F1':>8}")
        for method_name, metrics in methods.items():
            lines.append(
                f"{method_name:<30} {metrics['accuracy']*100:>7.2f}% "
                f"{metrics['weighted_f1']*100:>7.2f}% {metrics['macro_f1']*100:>7.2f}%"
            )
    return "\n".join(lines)
