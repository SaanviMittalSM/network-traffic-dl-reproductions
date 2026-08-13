"""Contrastive pretraining loop (Section IV-E / Table I)."""
import copy

import torch
from torch.utils.data import DataLoader

from config import FlowCLIPConfig
from losses import clip_loss
from model import DomainTextEncoder, TrafficEncoder


def pretrain(
    traffic_encoder: TrafficEncoder,
    domain_encoder: DomainTextEncoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: FlowCLIPConfig,
    device: torch.device,
    log_every: int = 50,
):
    """Trains traffic_encoder + domain_encoder jointly with the CLIP-style loss.

    Uses AdamW, early stopping on validation loss (patience from cfg), and restores the
    best-val-loss checkpoint at the end, per Section V-A / Table I.

    Returns:
        (traffic_encoder, domain_encoder, history) with the best-val-loss weights loaded.
    """
    traffic_encoder.to(device)
    domain_encoder.to(device)
    params = list(traffic_encoder.parameters()) + list(domain_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(cfg.pretrain_epochs):
        traffic_encoder.train()
        domain_encoder.train()
        running_loss, n_batches = 0.0, 0
        for step, batch in enumerate(train_loader):
            features = batch["features"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            component_ids = batch["component_ids"].to(device)

            traffic_emb = traffic_encoder(features, padding_mask)
            domain_emb = domain_encoder(component_ids)
            loss = clip_loss(traffic_emb, domain_emb, cfg.contrastive_temperature)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        train_loss = running_loss / max(n_batches, 1)
        val_loss = _evaluate_loss(traffic_encoder, domain_encoder, val_loader, cfg, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = (
                copy.deepcopy(traffic_encoder.state_dict()),
                copy.deepcopy(domain_encoder.state_dict()),
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    if best_state is not None:
        traffic_encoder.load_state_dict(best_state[0])
        domain_encoder.load_state_dict(best_state[1])
    return traffic_encoder, domain_encoder, history


@torch.no_grad()
def _evaluate_loss(traffic_encoder, domain_encoder, loader, cfg, device):
    traffic_encoder.eval()
    domain_encoder.eval()
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        features = batch["features"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        component_ids = batch["component_ids"].to(device)
        traffic_emb = traffic_encoder(features, padding_mask)
        domain_emb = domain_encoder(component_ids)
        loss = clip_loss(traffic_emb, domain_emb, cfg.contrastive_temperature)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)
