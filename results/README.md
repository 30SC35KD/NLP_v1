# Results

Per-item Lean-verified predictions (`*.verified.jsonl`) and summary statistics
(`*.summary.json`) for the runs reported in the top-level README.

Each verified row: `sample_id`, `root_id`, `error_type`, `reply` (model output),
`status` (`pass` / `lean_fail` / `forbidden_construct`), `ok`, `error`.

Naming:

| prefix | meaning |
|---|---|
| `cx2_m0` | M0 (rebuilt control) on the 799 |
| `cxa_{C,gold,B,rand}` | SFT arms on the 799 |
| `dpo_cb` | DPO (C > B) on the 799 |
| `cxa_C_s2` | second training seed of the C arm |
| `m0_retry`, `m0_retry2` | M0 resampled (T=0.7) on the 799 |
| `m0_hist_full` | M0 full-history retry (799, failures only) |
| `m0_*_ot_tme_view`, `cxa_*_ot_tme_view` | official APRIL test TME subset (285) |
| `m0_hist_ot_full` | official-test full-history retry |
| `a15x_*` | 1.5B replication (M0, arms, DPO, retry) |
