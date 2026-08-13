"""Wires the pure feature-transform functions in features.py to the real cesnet-datazoo
CESNET-QUIC22 dataset, and builds PyTorch Dataset/DataLoader objects for FlowCLIP.

Confirmed against the installed cesnet-datazoo package source (not just docs) before writing this:
- CESNET_QUIC22 predefined time periods are W-2022-44..47, matching the paper's Weeks 1-4 exactly.
- PPI_MAX_LEN = 30, matching the paper's "first 30 packets".
- The raw PPI array has shape (N, 3, 30) with channels [IPT, DIR, SIZE] for QUIC (UDP_PPI_CHANNELS)
  - IPT is time since the immediately preceding packet (any direction) - exactly what the paper
    describes as the raw feature it derives direction-aware IAT from.
  - DIR is direction as {+1, -1}, with 0 used for zero-padded (non-existent) packet positions,
    which is also how flow length < 30 is represented.
- The SNI domain field is in column QUIC_SNI, available via `return_other_fields=True`.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from cesnet_datazoo.config import AppSelection, DatasetConfig
from cesnet_datazoo.datasets import CESNET_QUIC22

from features import (FeatureScaler, build_component_vocab, build_label_space, canonicalize_domain,
                      direction_aware_iat, domain_to_component_ids, signed_size)

TRAIN_PERIOD = "W-2022-44"   # Week 1
TEST_PERIODS = ["W-2022-45", "W-2022-46", "W-2022-47"]  # Weeks 2-4


def _make_config(dataset, train_period_name, test_period_name, train_size, val_known_size,
                  test_known_size, random_state=42, need_val_set=True):
    return DatasetConfig(
        dataset=dataset,
        apps_selection=AppSelection.ALL_KNOWN,
        train_period_name=train_period_name,
        test_period_name=test_period_name,
        train_size=train_size,
        val_known_size=val_known_size,
        test_known_size=test_known_size,
        need_val_set=need_val_set,
        return_other_fields=True,
        random_state=random_state,
        # Windows spawns a fresh interpreter per DataLoader worker, which requires the calling
        # script to be guarded by `if __name__ == "__main__":` and is otherwise slow/fragile.
        # At this subset scale (tens/hundreds of thousands of rows, not 153M) there's no real
        # need for parallel loading, so we just disable workers entirely.
        train_workers=0,
        val_workers=0,
        test_workers=0,
    )


def load_week1_train_val(data_root: str, size: str, train_size, val_known_size, random_state=42):
    """Loads Week-1 train+val split (used for pretraining, probing, and baseline training)."""
    dataset = CESNET_QUIC22(data_root, size=size)
    cfg = _make_config(dataset, TRAIN_PERIOD, TRAIN_PERIOD, train_size, val_known_size, 1)
    dataset.set_dataset_config_and_initialize(cfg)
    train_df = dataset.get_train_df()
    val_df = dataset.get_val_df()
    return train_df, val_df, cfg.sni_column


def load_test_week(data_root: str, size: str, test_period_name: str, test_known_size, random_state=42):
    """Loads one test-week dataframe (train period is fixed to Week 1 so vocab/labels line up).

    need_val_set=False here: we don't need a validation split for this call (we already have one
    from load_week1_train_val), and skipping it avoids cesnet-datazoo's stratified train/val split
    failing when a tiny dummy train_size is smaller than the number of classes.
    """
    dataset = CESNET_QUIC22(data_root, size=size)
    cfg = _make_config(dataset, TRAIN_PERIOD, test_period_name, 1000, 1, test_known_size, need_val_set=False)
    dataset.set_dataset_config_and_initialize(cfg)
    test_df = dataset.get_test_df()
    return test_df, cfg.sni_column


class DomainVocabAndLabels:
    """Built once from the Week-1 train split; reused (frozen) for val/test and all downstream
    weeks, per Section IV-C."""

    def __init__(self, train_domains: list[str], min_freq: int = 2, coverage: float = 0.99,
                 max_components: int = 8, other_label: str = "other"):
        self.max_components = max_components
        self.vocab = build_component_vocab(train_domains, min_freq=min_freq)
        canonical = [canonicalize_domain(d, self.vocab) for d in train_domains]
        self.canon_to_label = build_label_space(canonical, coverage=coverage, other_label=other_label)
        self.other_label = other_label
        label_names = sorted(set(self.canon_to_label.values()))
        self.label_to_id = {name: i for i, name in enumerate(label_names)}

    def n_classes(self) -> int:
        return len(self.label_to_id)

    def domain_to_label_id(self, domain: str) -> int:
        canon = canonicalize_domain(domain, self.vocab)
        label = self.canon_to_label.get(canon, self.other_label)
        return self.label_to_id[label]

    def domain_to_component_ids(self, domain: str) -> np.ndarray:
        return domain_to_component_ids(domain, self.vocab, self.max_components)


class FlowCLIPDataset(Dataset):
    """Wraps a cesnet-datazoo dataframe into (features, padding_mask, component_ids, label).

    `scaler`: a fitted FeatureScaler to reuse (for val/test splits), or None to fit a fresh one
    from this dataframe (for the train split - do this only once, then pass it to val/test).
    The fitted scaler is exposed as `self.scaler` either way.
    """

    def __init__(self, df, sni_column: str, vocab_and_labels: DomainVocabAndLabels,
                 scaler: "FeatureScaler | None" = None):
        ppi = np.stack(df["PPI"].to_numpy())  # (N, 3, 30) = [IPT, DIR, SIZE]
        raw_ipt, direction, size = ppi[:, 0, :], ppi[:, 1, :], ppi[:, 2, :]

        da_iat = direction_aware_iat(raw_ipt, direction)
        s_size = signed_size(size, direction)
        raw_features = np.stack([da_iat, s_size], axis=-1).astype(np.float32)  # (N, 30, 2)
        self.padding_mask = (direction == 0)  # (N, 30) bool, True = padded position

        self.scaler = scaler if scaler is not None else FeatureScaler.fit(raw_features, self.padding_mask)
        self.features = self.scaler.transform(raw_features, self.padding_mask)

        domains = df[sni_column].astype(str).to_numpy()
        self.component_ids = np.stack([vocab_and_labels.domain_to_component_ids(d) for d in domains])
        self.labels = np.array([vocab_and_labels.domain_to_label_id(d) for d in domains], dtype=np.int64)
        self.domains = domains

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "features": torch.from_numpy(self.features[idx]),
            "padding_mask": torch.from_numpy(self.padding_mask[idx]),
            "component_ids": torch.from_numpy(self.component_ids[idx]),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
