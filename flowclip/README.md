# FlowCLIP Reproduction

Reimplementation of Choi, "FlowCLIP: Contrastive Pretraining Using Domain Names for Encrypted
Traffic Classification" (arXiv:2606.17746).

**No official code exists for this paper** (checked the paper text and searched the web) — this
is a from-scratch reimplementation based on the architecture, hyperparameters (Table I), and data
pipeline (Section IV) described in the paper.

## Scope of this reproduction

The paper pretrains on the full CESNET-QUIC22 dataset (~153M QUIC flows over one month). This
reproduction instead uses the CESNET DataZoo's smaller pre-sized subset, to keep the experiment
tractable on a single consumer GPU. This means:
- The domain-canonicalization vocabulary and class count will differ from the paper's 1,915
  classes (computed on the full Week-1 data).
- Absolute accuracy/F1 numbers are expected to be lower than the paper's, since training data
  volume matters a lot for a contrastive-pretraining approach like this.
- The comparison that matters is *relative*: does FlowCLIP's pretrained encoder still beat the
  1-NN and XGBoost baselines, and come close to a supervised Transformer trained directly on the
  task, the way it does in the paper?

## Status

Work in progress. See the top-level project README for overall status.

## Layout

- `src/data.py` — CESNET DataZoo loading, direction-aware inter-arrival-time feature computation,
  domain-name canonicalization
- `src/model.py` — TrafficEncoder (Transformer) and DomainTextEncoder
- `src/losses.py` — CLIP-style symmetric contrastive loss
- `src/pretrain.py` — contrastive pretraining
- `src/probe.py` — linear/MLP probing of the frozen encoder, and the supervised-Transformer
  ablation baseline
- `src/baselines.py` — 1-NN and XGBoost baselines
- `src/evaluate.py` — metrics and results-table generation
- `src/config.py` — hyperparameters (Table I of the paper)

## Results

TBD — filled in once the pipeline runs end-to-end.
