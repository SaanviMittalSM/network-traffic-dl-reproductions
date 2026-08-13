"""Linear/MLP probing of a frozen pretrained TrafficEncoder, and the supervised-Transformer
ablation baseline that trains the same architecture end-to-end (Section IV-E, Table IV)."""
import copy

import torch
import torch.nn.functional as F

from config import FlowCLIPConfig
from model import LinearProbeHead, MLPProbeHead, SupervisedTransformer, TrafficEncoder


def _train_classifier(model: torch.nn.Module, forward_fn, train_loader, val_loader,
                       cfg: FlowCLIPConfig, device: torch.device, log_every: int = 50):
    """Shared cross-entropy training loop with early stopping. `forward_fn(model, batch, device)`
    computes logits; `model`'s trainable parameters (only) are optimized and checkpointed."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(cfg.probe_epochs):
        model.train()
        running_loss, n_batches = 0.0, 0
        for step, batch in enumerate(train_loader):
            logits = forward_fn(model, batch, device)
            labels = batch["label"].to(device)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_acc = _evaluate_classifier(model, forward_fn, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def _evaluate_classifier(model, forward_fn, loader, device):
    model.eval()
    total_loss, n_batches, correct, total = 0.0, 0, 0, 0
    for batch in loader:
        logits = forward_fn(model, batch, device)
        labels = batch["label"].to(device)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        n_batches += 1
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(n_batches, 1), correct / max(total, 1)


class _FrozenEncoderProbe(torch.nn.Module):
    """Wraps a frozen TrafficEncoder + trainable head so the shared training loop above can
    checkpoint/optimize just the head while still routing the forward pass through the encoder."""

    def __init__(self, traffic_encoder: TrafficEncoder, head: torch.nn.Module):
        super().__init__()
        self.traffic_encoder = traffic_encoder
        self.head = head
        for p in self.traffic_encoder.parameters():
            p.requires_grad_(False)

    def forward(self, features, padding_mask):
        with torch.no_grad():
            pooled = self.traffic_encoder.encode(features, padding_mask)
        return self.head(pooled)

    def train(self, mode: bool = True):
        # Keep the frozen encoder in eval mode (disables its dropout) regardless of self.train()/eval().
        self.head.train(mode)
        self.traffic_encoder.eval()
        return self


def linear_probe(traffic_encoder: TrafficEncoder, n_classes: int, train_loader, val_loader,
                  cfg: FlowCLIPConfig, device: torch.device, mlp: bool = False):
    """Freezes traffic_encoder, trains a linear (or MLP, per Table IV ablation) head on top."""
    head = MLPProbeHead(cfg.d_model, n_classes) if mlp else LinearProbeHead(cfg.d_model, n_classes)
    probe = _FrozenEncoderProbe(traffic_encoder, head).to(device)

    def forward_fn(model, batch, device):
        return model(batch["features"].to(device), batch["padding_mask"].to(device))

    probe, history = _train_classifier(probe, forward_fn, train_loader, val_loader, cfg, device)
    return probe.head, history


def train_supervised_transformer(n_classes: int, train_loader, val_loader, cfg: FlowCLIPConfig, device: torch.device):
    """Table IV ablation baseline: same TrafficEncoder architecture, trained end-to-end with
    cross-entropy directly on the downstream labels (no contrastive pretraining)."""
    model = SupervisedTransformer(cfg.packet_limit, cfg.d_model, cfg.n_heads, cfg.n_layers,
                                   cfg.ffn_dim, cfg.dropout, n_classes).to(device)

    def forward_fn(model, batch, device):
        return model(batch["features"].to(device), batch["padding_mask"].to(device))

    model, history = _train_classifier(model, forward_fn, train_loader, val_loader, cfg, device)
    return model, history
