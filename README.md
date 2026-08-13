# Network Traffic DL Papers — Adapted Implementations

Reproductions and adaptations of the deep-learning-for-network-traffic papers collected in the
parent `network_traffic_papers/` directory.

## Papers

| Paper | Repo status | Status in this project |
|---|---|---|
| **FlowCLIP** — Choi, "Contrastive Pretraining Using Domain Names for Encrypted Traffic Classification" (arXiv:2606.17746) | No public code released | **In progress** — see [`flowclip/`](flowclip/) |
| Synecdoche — Xiao et al., "Efficient and Accurate In-Network Traffic Classification via Direct Packet Sequential Pattern Matching" (arXiv:2512.21116) | https://github.com/swampx/Synecdoche | Not started — see [`synecdoche/`](synecdoche/) |
| FreeUp — Lian et al., "Decompose to Understand, Fuse to Detect: Frequency-Decoupled Anomaly Detection for Encrypted Network Traffic" (arXiv:2605.02970) | https://github.com/ikun0124/FreeUp | Not started — see [`freeup/`](freeup/) |
| TAO-Net — Wang et al., "Two-stage Adaptive OOD classification Network for fine-grained encrypted traffic classification" (Neurocomputing 2026) | https://github.com/WaIdo/TAO-NET | Not started — see [`tao-net/`](tao-net/) |
| FlowPic — Shapira & Shavitt, "A Generic Representation for Encrypted Traffic Classification and Applications Identification" (IEEE TNSM 2021) | https://github.com/talshapira/FlowPic | **Blocked on dataset access** — see [`flowpic/`](flowpic/) |

## Current focus

Per the assigned starting point, this project currently reproduces **FlowCLIP**, since it's the
most recent paper. FlowPic's code has been vendored and read in full (see `flowpic/README.md` for
what adaptation work it needs and why it's currently blocked on gated dataset access). Synecdoche
and FreeUp have official code and haven't been started yet.

Each paper's PDF lives one directory up, in `../`.
