# Reference mining pipeline

These scripts are the mining pipeline (from the Codx pilot) that turned the frozen
2,200-root pool into the 192 training labels used by the main experiment:

* `freeze.py` — builds `mining_pool.jsonl` (2,200) and the frozen 799 confirmation set:
  reference proof body <= 384 tokens, full item <= 2048, root-disjoint split.
* `mine_labels.py` — for each pool item where the M0 attempt fails: tokenise A and B,
  align with difflib, keep 2 <= k <= 4 edit blocks, enumerate strict non-empty subsets
  ordered by `(block count, mask)`, Lean-compile, and emit the first passing child as C.
* `prepare_training.py` — 58 old roots + first 134 new labels (preregistered hash order) = 192.
* `generate.py` / `train.py` / `evaluate.py` / `history.py` — the original sampling,
  SFT and evaluation drivers (also the full-history retry prompt used as a baseline).

They expect the original experiment directory layout and the `core.py` helper module of
that pipeline. They are included for reference; the runnable entry points for the main
experiment are in `../pipeline/` (which contains a self-contained copy of `core.py`).
