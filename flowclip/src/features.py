"""Pure feature-transform functions for FlowCLIP (Section IV-C of the paper).

Kept separate from data.py (which wires these up to the real cesnet-datazoo dataset) so they can
be unit tested against hand-computed examples without needing the dataset downloaded.
"""
import numpy as np


def direction_aware_iat(raw_ipt: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Computes direction-aware inter-arrival time per Section IV-C.

    Definition: elapsed time since the previous packet sent in the *same* direction. The first
    packet in a flow gets 0. The first packet of a given direction (wherever it first appears in
    the flow) gets the time since the immediately preceding packet (raw_ipt at that position),
    since there is no earlier same-direction packet to measure from. Subsequent same-direction
    packets accumulate the intervening opposite-direction packets' raw IPTs automatically, because
    raw_ipt is cumulative-summed into absolute (flow-relative) timestamps first.

    Args:
        raw_ipt: (N, L) time since the immediately preceding packet (any direction). Position 0
            is 0 by convention (dataset padding also reads as 0, which is harmless here since
            those positions are masked out downstream by the direction==0 padding convention).
        direction: (N, L) values in {+1, -1, 0}, 0 meaning a zero-padded (non-existent) packet.

    Returns:
        (N, L) direction-aware IAT, 0 at padded positions.
    """
    n, length = raw_ipt.shape
    t = np.cumsum(raw_ipt, axis=1)  # flow-relative absolute time at each position
    da_iat = np.zeros((n, length), dtype=raw_ipt.dtype)

    last_time = {1: np.full(n, np.nan), -1: np.full(n, np.nan)}
    for i in range(length):
        for d in (1, -1):
            is_d = direction[:, i] == d
            if not np.any(is_d):
                continue
            has_prior = ~np.isnan(last_time[d])
            first_occurrence = is_d & ~has_prior
            has_previous = is_d & has_prior
            da_iat[first_occurrence, i] = raw_ipt[first_occurrence, i]
            da_iat[has_previous, i] = t[has_previous, i] - last_time[d][has_previous]
            last_time[d][is_d] = t[is_d, i]
    return da_iat


def signed_size(size: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Signed packet size: +size for client->server, -size for server->client, 0 at padding."""
    return size * direction


class FeatureScaler:
    """Z-score-normalizes (direction-aware IAT, signed size) per channel, fit on train data only.

    Not mentioned in the paper, but necessary in practice: real CESNET-QUIC22 flows contain
    extreme outlier inter-arrival times (observed up to ~81 seconds vs. a ~267ms mean, from idle
    connections), which overflow an unnormalized Transformer forward pass. After standardizing,
    we additionally clip to +/-`clip` standard deviations as a hard safety bound against whatever
    outliers remain in the tail - a single freak value should never be able to blow up training.
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray, clip: float = 10.0):
        self.mean = mean  # shape (2,) - [iat, size]
        self.std = std
        self.clip = clip

    @classmethod
    def fit(cls, features: np.ndarray, padding_mask: np.ndarray, clip: float = 10.0) -> "FeatureScaler":
        """features: (N, L, 2), padding_mask: (N, L) bool (True = padded)."""
        valid = ~padding_mask
        mean = np.array([features[..., c][valid].mean() for c in range(features.shape[-1])])
        std = np.array([features[..., c][valid].std() for c in range(features.shape[-1])])
        std[std == 0] = 1.0
        return cls(mean, std, clip=clip)

    def transform(self, features: np.ndarray, padding_mask: np.ndarray) -> np.ndarray:
        normalized = (features - self.mean) / self.std
        normalized = np.clip(normalized, -self.clip, self.clip)
        normalized[padding_mask] = 0.0
        return normalized.astype(np.float32)


def split_domain_components(domain: str) -> list[str]:
    """Splits a domain into dot-separated components, e.g. 'mail.google.com' -> ['mail','google','com']."""
    return domain.split(".") if domain else []


def order_tld_to_subdomain(components: list[str]) -> list[str]:
    """Reorders dot-split components (left=most specific) into TLD->subdomain order.

    e.g. ['mail', 'google', 'com'] -> ['com', 'google', 'mail'], matching the paper's stated
    ordering for the domain text encoder's positional embeddings.
    """
    return list(reversed(components))


def build_component_vocab(domains: list[str], min_freq: int = 2) -> dict[str, int]:
    """Builds the component vocabulary from a set of (Week-1) domain names.

    Components appearing at least `min_freq` times are kept; everything else maps to <unk> at
    canonicalization time. Reserves index 0 for padding and 1 for <unk>.
    """
    from collections import Counter
    counts = Counter()
    for domain in domains:
        counts.update(split_domain_components(domain))
    vocab = {"<pad>": 0, "<unk>": 1}
    for component, count in counts.items():
        if count >= min_freq and component not in vocab:
            vocab[component] = len(vocab)
    return vocab


def canonicalize_domain(domain: str, vocab: dict[str, int]) -> str:
    """Replaces out-of-vocabulary components with <unk> and rejoins, e.g. canonicalization key."""
    components = split_domain_components(domain)
    canon = [c if c in vocab else "<unk>" for c in components]
    return ".".join(canon)


def domain_to_component_ids(domain: str, vocab: dict[str, int], max_components: int) -> np.ndarray:
    """Encodes a domain (already canonicalized or not - OOV components map to <unk> either way)
    as a fixed-length, TLD-first array of vocab ids, zero-padded/truncated to max_components."""
    components = order_tld_to_subdomain(split_domain_components(domain))
    ids = [vocab.get(c, vocab["<unk>"]) for c in components][:max_components]
    ids += [vocab["<pad>"]] * (max_components - len(ids))
    return np.array(ids, dtype=np.int64)


def build_label_space(canonical_domains, coverage: float = 0.99, other_label: str = "other") -> dict[str, str]:
    """Buckets canonicalized domain names into a fixed label space.

    Keeps the most frequent canonicalized names accounting for `coverage` fraction of the input
    traffic (by count), maps everything else to `other_label`. Returns a mapping from
    canonicalized-domain -> final class label (identity for kept names, `other_label` for the rest).
    """
    from collections import Counter
    counts = Counter(canonical_domains)
    total = sum(counts.values())
    target = coverage * total
    running = 0
    mapping = {}
    for name, count in counts.most_common():
        if running >= target:
            mapping[name] = other_label
        else:
            mapping[name] = name
            running += count
    return mapping
