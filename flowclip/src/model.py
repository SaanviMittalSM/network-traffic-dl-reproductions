"""FlowCLIP model: TrafficEncoder + DomainTextEncoder (Section IV-D of the paper).

Implementation notes on details the paper doesn't fully pin down:
- The paper doesn't specify how the raw (IAT, signed-size) pairs are embedded into d_model before
  the Transformer, or whether the traffic encoder uses positional embeddings. We use a linear
  input projection plus a learnable positional embedding (standard Transformer practice, and
  necessary since self-attention alone is permutation-invariant and packet order matters).
- The paper doesn't specify the projection head's output dimensionality separately from d_model;
  we project d_model -> d_model, matching common CLIP-style practice where the joint embedding
  space has the same size as the encoder's hidden size.
"""
import torch
import torch.nn as nn


class TrafficEncoder(nn.Module):
    """Transformer encoder over (direction-aware IAT, signed packet size) sequences."""

    def __init__(self, packet_limit: int, d_model: int, n_heads: int, n_layers: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.packet_limit = packet_limit
        self.input_proj = nn.Linear(2, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, packet_limit, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        # enable_nested_tensor=False: PyTorch's nested-tensor fast path for masked encoders
        # produces NaN outputs for fully-padded query positions (they have no valid keys to
        # attend to, including themselves, so softmax is over all -inf). We zero those positions
        # out via the padding mask during pooling anyway, but NaN * 0 = NaN, so it still poisons
        # the pooled output unless we either disable the fast path or scrub NaNs post-encoder.
        # We do both, since either alone is a reasonable fix but together it's belt-and-suspenders.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.projection = nn.Linear(d_model, d_model)

    def _encode_pooled(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(features) + self.pos_embedding
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = torch.nan_to_num(x, nan=0.0)
        non_pad = (~padding_mask).unsqueeze(-1).float()
        pooled = (x * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)
        return pooled

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, packet_limit, 2) - direction-aware IAT and signed packet size.
            padding_mask: (batch, packet_limit) bool, True where the position is zero-padded.
        Returns:
            (batch, d_model) L2-normalized flow embedding.
        """
        pooled = self._encode_pooled(features, padding_mask)
        z = self.projection(pooled)
        return nn.functional.normalize(z, dim=-1)

    def encode(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """Pooled representation before the projection head - used for linear/MLP probing."""
        return self._encode_pooled(features, padding_mask)


class DomainTextEncoder(nn.Module):
    """Encodes a domain name as an ordered (TLD -> subdomain) sequence of components."""

    def __init__(self, vocab_size: int, max_components: int, d_model: int, padding_idx: int = 0):
        super().__init__()
        self.max_components = max_components
        self.component_embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_components, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.projection = nn.Linear(d_model, d_model)
        self.padding_idx = padding_idx

    def forward(self, component_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            component_ids: (batch, max_components) int64, 0 = padding.
        Returns:
            (batch, d_model) L2-normalized domain embedding.
        """
        non_pad = (component_ids != self.padding_idx).unsqueeze(-1).float()
        x = self.component_embedding(component_ids) + self.pos_embedding
        pooled = (x * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)
        z = self.projection(pooled)
        return nn.functional.normalize(z, dim=-1)


class LinearProbeHead(nn.Module):
    def __init__(self, d_model: int, n_classes: int):
        super().__init__()
        self.linear = nn.Linear(d_model, n_classes)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled)


class MLPProbeHead(nn.Module):
    """Table IV ablation: 2-layer MLP head, hidden=256, GELU, dropout=0.1."""

    def __init__(self, d_model: int, n_classes: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)


class SupervisedTransformer(nn.Module):
    """The Table IV ablation baseline: same TrafficEncoder architecture, trained end-to-end
    with cross-entropy directly on the downstream labels (no contrastive pretraining)."""

    def __init__(self, packet_limit: int, d_model: int, n_heads: int, n_layers: int, ffn_dim: int,
                 dropout: float, n_classes: int):
        super().__init__()
        self.encoder = TrafficEncoder(packet_limit, d_model, n_heads, n_layers, ffn_dim, dropout)
        self.head = LinearProbeHead(d_model, n_classes)

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder.encode(features, padding_mask)
        return self.head(pooled)
