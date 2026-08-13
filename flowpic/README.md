# FlowPic Reproduction

Shapira & Shavitt, "FlowPic: A Generic Representation for Encrypted Traffic Classification and
Applications Identification" (IEEE TNSM 2021; originally IEEE INFOCOM WKSHPS 2019).

Official code: [talshapira/FlowPic](https://github.com/talshapira/FlowPic) (MIT licensed). Vendored
verbatim into [`upstream/`](upstream/) at commit `000927f` for reference and attribution, per the
license terms. Anything we adapt lives outside `upstream/` so the original code stays untouched.

## What the paper does, in one paragraph

For each unidirectional flow, take the (packet size, arrival time) pairs from a 60-second window,
normalize arrival time into `[0, 1500]` and clip size into `[0, 1500]`, and bin them into a
1500×1500 2D histogram — a "FlowPic" image. Feed that image into a small LeNet-5-style CNN
(`Conv(10, 10x10, stride 5) → ReLU → MaxPool → Conv(20, 10x10, stride 5) → ReLU → Dropout →
MaxPool → Flatten → Dense(64) → Dropout → Dense(num_classes, softmax)`). Trained/evaluated on the
public **ISCX-VPN** and **ISCX-Tor** datasets (from UNB) plus a small private capture, across
several sub-tasks: traffic-category classification (VoIP/Video/Chat/Browsing/File-Transfer) under
non-VPN/VPN/Tor, "class vs. all" binary tasks, and application identification.

## What I found inspecting `upstream/` (before writing any adaptation code)

**The 2D-histogram construction (`sessions_plotter.py`) is small, clean, and directly portable
as-is** — it's plain numpy/matplotlib, no deprecated APIs, and matches the paper's Section IV
exactly (`session_2d_histogram`, `TPS=60`).

**Everything else needs real adaptation work before it can run:**

1. **The pcap-parsing script (`generic_parser.py`) is Python 2 code that no longer runs on
   Python 3** — e.g. `dict.iteritems()` (removed in Python 3), `open(path, 'wb')` + `csv.writer`
   without `newline=''` (produces malformed CSVs on Python 3), and it shells out to `editcap`
   (part of Wireshark/tshark) as a pcap-repair fallback.

2. **The per-category CSV filtering (`traffic_csv_merger.py`) is not portable at all.** It
   disentangles a specific traffic category from background noise within each pcap capture using
   *hardcoded IP-address prefixes and rate/duration thresholds specific to the authors' own
   capture session* (e.g. literal conditions like `"185.60." in row[1]` to isolate WhatsApp, or
   `"216.58." in row[1]` for Hangouts/Google) — commented-out variants exist per dataset/category,
   meaning the "right" filter has to be manually selected and hand-tuned per run. This isn't a bug
   to fix; it's inherently non-reproducible by a third party without redoing that manual analysis
   from scratch on a new capture.

3. **The model notebook (`overlap_multiclass_reg_non_bn.ipynb`) uses a Keras/TensorFlow 1.x-era
   API that no longer exists in modern TensorFlow 2.x / Keras 3**: `keras.layers.normalization`
   import path, `model.fit_generator` (removed), `model.predict_classes` (removed),
   `keras.utils.np_utils.to_categorical` (moved). The actual architecture is tiny and simple
   (confirmed to match the paper exactly, see above) — porting the ~40 lines that define and train
   the model to current `tf.keras` is straightforward; it's specifically these four API calls that
   need updating.

4. **Storage/memory footprint is large.** Each FlowPic sample is a full 1500×1500 array — the
   notebook loads its entire train/val/test sets as in-memory numpy arrays (e.g. 3,350 training
   samples already implies several GB), so reproducing the paper's dataset sizes needs either
   batched/on-disk loading or a deliberately reduced sample count.

5. **Dataset access is gated, not a direct download**, and this is the actual blocker for actually
   running anything:
   - The authors' own *preprocessed* CSVs (which would let us skip steps 1-2 entirely) are behind
     a Google Drive link that requires requesting access from the owner — not something scriptable.
   - The raw **ISCX-VPN** pcaps (28GB) and **ISCX-Tor** pcaps (22GB) are behind UNB's CIC
     registration form (name/email/organization) at cicresearch.ca — which also returned a server
     error when checked. This needs a human to fill in real identity details; not something to
     submit on your behalf with fabricated info.
   - A Kaggle mirror (`jiecdeng/240iscx`) surfaced in search results but wasn't verified.

## Status

Code vendored and read in full; architecture and preprocessing logic confirmed against the paper.
**Blocked on dataset access** — see the options below. Not started: Python 3 port of
`generic_parser.py`, replacement labeling scheme (since the authors' per-flow IP-heuristic
filtering isn't reproducible), and the Keras 3 port of the model notebook.

## Options for getting data, to decide before continuing

1. You register at cicresearch.ca yourself (needs your real name/email/org) and download the raw
   ISCX-VPN/ISCX-Tor pcaps — most faithful to the paper's actual dataset, but ~50GB combined and
   the registration form was erroring when checked.
2. You request access to the author's preprocessed CSVs via the Google Drive link in the
   repo's README — skips the messiest parsing/filtering work, but requires the author to manually
   approve, timeline unknown.
3. Try the Kaggle mirror (`kaggle.com/datasets/jiecdeng/240iscx`) if you have Kaggle credentials
   set up — unverified contents, but potentially immediately scriptable.
4. Scale down further: use a different, more accessible public labeled-pcap dataset and derive
   labels from filenames/folder structure (the standard approach most other ISCX-VPN papers take,
   rather than the authors' bespoke per-flow filtering) — biggest deviation from the paper, but
   fully within reach without waiting on anyone.
