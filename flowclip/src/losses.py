"""CLIP-style symmetric contrastive loss (Section IV-E)."""
import torch
import torch.nn.functional as F


def clip_loss(traffic_emb: torch.Tensor, domain_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Args:
        traffic_emb: (batch, d) L2-normalized traffic flow embeddings.
        domain_emb: (batch, d) L2-normalized domain name embeddings, paired index-for-index
            with traffic_emb.
        temperature: fixed temperature tau, per Table I.
    Returns:
        scalar loss - average of the traffic->domain and domain->traffic InfoNCE losses.
    """
    logits = (traffic_emb @ domain_emb.t()) / temperature
    targets = torch.arange(logits.size(0), device=logits.device)
    loss_t2d = F.cross_entropy(logits, targets)
    loss_d2t = F.cross_entropy(logits.t(), targets)
    return (loss_t2d + loss_d2t) / 2.0
