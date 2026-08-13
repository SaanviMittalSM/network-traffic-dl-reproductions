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

The FlowPic paper (Shapira & Shavitt, IEEE TNSM 2021) is also in the parent directory as
foundational background reading; it has no repo, and its LeNet-5-style CNN is simple enough to
reimplement later if needed.

## Current focus

Per the assigned starting point, this project currently reproduces only **FlowCLIP**, since it's
the most recent paper. The other three papers have official code and will be adapted in later
passes — see their folders for placeholder notes.

Each paper's PDF lives one directory up, in `../`.
