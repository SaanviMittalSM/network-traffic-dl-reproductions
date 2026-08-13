"""FlowCLIP hyperparameters, per Table I of the paper (arXiv:2606.17746).

Deviation from the paper: PACKET_LIMIT here is 30 (matches the paper and also happens to be
cesnet-datazoo's PPI_MAX_LEN, so no truncation/padding mismatch between the two).
"""
from dataclasses import dataclass


@dataclass
class FlowCLIPConfig:
    # Data
    packet_limit: int = 30
    # Not specified numerically in the paper (Section IV-C just says domain names are decomposed
    # into ordered dot-separated components) - 8 covers the vast majority of real-world domains
    # (e.g. mail.google.com -> 3 components) with headroom for deeper subdomains.
    domain_max_components: int = 8

    # Architecture (Table I)
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1

    # Optimization (Table I)
    batch_size: int = 1024
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    contrastive_temperature: float = 0.07
    # Not in the paper's Table I, but standard practice for Transformer training and needed in
    # practice: without it, a single outlier batch (e.g. a flow with an unusually large gap
    # between packets) can produce an exploding gradient that collapses the traffic encoder to a
    # degenerate constant output (observed empirically: contrastive loss jumping to exactly
    # ln(batch_size), i.e. random-chance cross-entropy, and staying there).
    max_grad_norm: float = 1.0

    # Training (Table I)
    pretrain_epochs: int = 50
    probe_epochs: int = 50
    early_stopping_patience: int = 10

    # Reproducibility
    split_seed: int = 42
    train_seed: int = 0
