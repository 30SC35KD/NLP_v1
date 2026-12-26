# Learning to Repair Lean 4 Proofs from Model Failures

Verifier-guided mining of minimal repair targets, and fine-tuning a 7B / 1.5B
Qwen2.5-Coder model with SFT and DPO on a single 24 GB GPU.

This repository contains the code, the training/evaluation data, and the raw prediction
files behind the results reported in the final report (NLP Track C).

---

## 1. Method in one paragraph

Given an incorrect proof **A** from APRIL and the model's own failed attempt **B**:

1. tokenise A and B, align them with `difflib`, and collect the `k` non-equal edit blocks
   (keep only `2 <= k <= 4`);
2. enumerate the proper non-empty subsets of those blocks, ordered by
   `(number of blocks, mask value)`, and Lean-compile each candidate;
3. the **first subset that compiles is C** — the mined target. It never reads the
   reference proof (`reference_used = False`);
4. fine-tune the model with **SFT** on C, or with **DPO** using `C` as chosen and `B` as
   rejected (plus an NLL anchor on C).

Four matched arms share the same prompts, initialisation, optimiser, step budget and
replay data and differ **only** in the target text: `C`, `gold`, `B`, `rand`.

---

## 2. Main results

Frozen 799-root short-TME confirmation set, greedy decoding, whole-file Lean 4 verification.

| arm | passed | rate | vs M0 |
|---|---|---|---|
| M0 (base student) | 608 | 76.1 % | — |
| SFT on `C` | 647 | 81.0 % | +4.88 pp |
| SFT on `gold` | 646 | 80.9 % | +4.76 pp |
| SFT on `B` (unverified failure) | 538 | 67.3 % | −8.76 pp |
| SFT on `rand` (random subset of B's edits) | 607 | 76.0 % | −0.13 pp |
| **DPO (C > B)** | **659** | 82.5 % | **+6.38 pp** |

Retry cascade (M0 first attempt, then a second attempt; the second attempt is greedy for
the trained students and sampled at T = 0.7 for the M0 retry baselines):

| second attempt | cascade passed | gain vs M0 |
|---|---|---|
| M0 resample | 638 | +3.75 pp |
| M0 resample ×2 (3 attempts total) | 659 | +6.38 pp |
| M0 full-history retry (sees its own failure) | 666 | +7.26 pp |
| SFT `gold` | 670 | +7.76 pp |
| SFT `C` | 689 | +10.14 pp |
| **DPO (C > B)** | **690** | **+10.26 pp** |

Official APRIL test TME subset (285 roots after the same `prepare_pair` filter):

| | single shot | cascade |
|---|---|---|
| M0 | 171 | — |
| SFT `C` | 172 | 196 |
| SFT `gold` | 170 | 188 |
| M0 resample | 145 | 179 |

1.5B replication (same 799 roots, same 4,124-row M0 training data, same 2,200 pool):

| arm | passed | cascade |
|---|---|---|
| M0 | 461 | — |
| SFT `C` | 476 | 511 |
| SFT `gold` | 482 | 505 |
| SFT `B` | 429 | 490 |
| SFT `rand` | 437 | 488 |
| **DPO (C > B)** | **488** | **523** |
| M0 resample | 411 | 504 |

The two scales together: DPO is the best arm at both scales, while the single-shot
advantage of `C` over `gold` is a 7B-scale effect.

---

## 3. Repository layout

```
.
├── README.md
├── requirements.txt
├── pipeline/                # code + data, flat, exactly as run on the server
│   ├── core.py              # prompt, tokenisation, Lean verifier, helpers
│   ├── tth_train.py         # QLoRA SFT trainer (M0 stage and arm stage)
│   ├── dpo_train.py         # QLoRA DPO trainer (C > B, NLL anchor)
│   ├── tth_gen.py           # batched greedy sampling + Lean verification
│   ├── tth_mine.py          # subset mining (menu recording)
│   ├── cx_prep.py           # build eval view + tokenised items from labeled records
│   ├── cx_make_arms.py      # build the four matched arms
│   ├── cx_prep15.py         # tokenise the 4,128-row M0 training set
│   ├── cx_mine15.py         # 1.5B mining entry point
│   ├── cx_make_arms15x.py   # 1.5B four arms
│   ├── cx_stats2.py         # paired McNemar + bootstrap CIs
│   ├── cx_cascade2.py       # cascade (union) analysis
│   ├── dpo_stats.py         # DPO head-to-head statistics
│   ├── a15x_stats.py / a15x_tests.py / a15x_dpo_stats.py   # 1.5B statistics
│   ├── ot_build.py / ot_cascade2.py                        # official-test analysis
│   ├── overlap.py           # leakage audit (four axes)
│   ├── *.jsonl              # data (see section 6)
│   ├── codex_src/           # 192 labels, 64 replay, 799 confirmation records
│   └── cx_gold/             # recovered gold proofs for the 192 roots
├── codex_pipeline/          # the mining pipeline that produced the 192 labels
│   ├── freeze.py            # 3,167 -> 2,200 mining pool + 800 frozen confirmation
│   ├── mine_labels.py       # subset mining (2 <= k <= 4)
│   ├── prepare_training.py  # 58 old + 134 new = 192 training roots
│   └── ...                  # generate / train / evaluate helpers
├── lean_env/                # Lean project files (toolchain + lakefile + manifest)
└── results/                 # per-item verified predictions (*.verified.jsonl)
                             # and summary statistics (*.summary.json)
```

---

## 4. Requirements

* **GPU**: one 24 GB consumer card (RTX 4090 / A10). 4-bit NF4 QLoRA, peak ~24 GB for
  SFT and ~14 GB for DPO (the reference log-probs are precomputed).
* **Python**: 3.12; install with `pip install -r requirements.txt`.
* **Lean**: `leanprover/lean4:v4.22.0-rc4` and Mathlib at `v4.22.0-rc4`
  (rev `928758ac3743dc7f171fc66f450506723896f1c5`). The three project files are in
  `lean_env/`; the `.lake` build is ~5.8 GB.
* **Models**: `Qwen/Qwen2.5-Coder-7B-Instruct` and `Qwen/Qwen2.5-Coder-1.5B-Instruct`
  (the two share the same tokenizer).
* **Data**: the 799-root confirmation set and the 2,200-root mining pool are derived from
  APRIL train (`uw-math-ai/APRIL`); they are already in `pipeline/`.

### Setting up the Lean environment

```bash
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y
export PATH="$HOME/.elan/bin:$PATH"
cd lean_env && lake exe cache get      # downloads Mathlib oleans (~5.8 GB)
lake build                              # sanity check
```

Point the code at it:

```bash
export APRIL_ROOT=/path/to/your/workdir        # optional, see below
export MODEL_7B=/path/to/Qwen2.5-Coder-7B-Instruct
export LEAN_ENV=/path/to/lean_env
```

`core.py` reads `MODEL_7B` and `LEAN_ENV` (and `APRIL_ROOT` for the default
`MODEL_7B`/`M0_ADAPTER` paths). Everything else uses the current working directory, so
run all commands from inside `pipeline/`.

---

## 5. Reproducing the 7B main experiment

```bash
cd pipeline

# 0) tokenise the 4,128-row M0 training set (needs the Qwen tokenizer)
python cx_prep15.py                 # -> cx_train_tokens.jsonl (4,124 kept)

# 1) train the base student M0 (160 steps, ~8 min)
MODEL=$MODEL_7B
python tth_train.py --mode m0 --base $MODEL --data cx_train_tokens.jsonl \
  --steps 160 --accum 8 --lr 2e-4 --name control_rebuilt

# 2) the four matched SFT arms (64 steps, ~3 min each)
for arm in C gold B rand; do
  python tth_train.py --mode arm --base $MODEL --init checkpoints/control_rebuilt \
    --targets cxa_${arm}_tokens.jsonl --replay cx_replay_tokens.jsonl \
    --replay-every 4 --steps 64 --accum 4 --lr 2e-5 --name cxa_$arm
done

# 3) DPO on (chosen = C, rejected = B), 64 steps (~10 min)
python dpo_train.py --base $MODEL --init checkpoints/control_rebuilt \
  --labels codex_src/train.jsonl --replay cx_replay_tokens.jsonl \
  --beta 0.1 --anchor 0.2 --steps 64 --accum 4 --lr 2e-5 --name dpo_cb

# 4) evaluate every arm on the frozen 799 roots (greedy, 512 new tokens)
python tth_gen.py --adapter checkpoints/control_rebuilt --pool cx_eval_view --out cx2_m0 --batch 8 --new 512
python tth_gen.py --adapter checkpoints/cxa_C  --pool cx_eval_view --out cxa_C  --batch 8 --new 512
python tth_gen.py --adapter checkpoints/cxa_gold --pool cx_eval_view --out cxa_gold --batch 8 --new 512
python tth_gen.py --adapter checkpoints/cxa_B  --pool cx_eval_view --out cxa_B  --batch 8 --new 512
python tth_gen.py --adapter checkpoints/cxa_rand --pool cx_eval_view --out cxa_rand --batch 8 --new 512
python tth_gen.py --adapter checkpoints/dpo_cb --pool cx_eval_view --out dpo_cb --batch 8 --new 512

# 5) statistics
python cx_stats2.py cx2_m0 cxa_C cxa_gold cxa_B cxa_rand
python cx_cascade2.py
python dpo_stats.py
```

`results/` already contains the `*.verified.jsonl` files from the runs reported in the
table, so the non-GPU parts (steps 5 and the overlap audit) can be re-checked without
re-training:

```bash
cp ../results/*.verified.jsonl .    # the analysis scripts read from the cwd
python overlap.py                   # leakage audit, four axes
python cx_cascade2.py               # retry-cascade comparison
python dpo_stats.py                 # DPO head-to-head
```

### Retry baselines for the cascade

```bash
# M0 resample (T = 0.7)
python tth_gen.py --adapter checkpoints/control_rebuilt --pool cx_eval_view \
  --out m0_retry --batch 8 --new 512 --sample 0.7 --seed 1234
# full-history retry: M0 sees its own failed attempt (191 failures only)
python cx_hist2.py --pool cx_eval_view --m0 cx2_m0 --out m0_hist --new 640 --batch 4
```

---

## 6. Data files

| file | rows | content |
|---|---|---|
| `train_source.jsonl` | 4,128 | M0 training rows (APRIL train, TME + LME) |
| `cx_train_tokens.jsonl` (generated) | 4,124 | tokenised items for the M0 stage |
| `cx_pool.jsonl` | 2,200 | mining pool (short TME, reference proof ≤ 384 tokens) |
| `cx_eval_view.jsonl` | 799 | frozen confirmation set (same roots never used for mining) |
| `codex_src/train.jsonl` | 192 | labels: `row` (A), `positive_body` (C), `negative_model` (B) |
| `codex_src/replay.jsonl` | 64 | replay items from old supervised data |
| `codex_src/confirmation.jsonl` | 799 | raw confirmation records |
| `cx_replay_tokens.jsonl` | 64 | tokenised replay items |
| `cxa_{C,gold,B,rand}_tokens.jsonl` | 192 each | the four matched arm training sets |
| `cx_gold/gold.json` | 192 | gold proof bodies, recovered by matching `incorrect_proof` text |
| `labels15x.jsonl` | 156 | labels mined with the 1.5B M0 |
| `gold15x.json` | 156 | gold bodies for those roots |
| `a15x_{C,gold,B,rand}_tokens.jsonl` | 156 each | 1.5B arms |
| `m15x_pool.verified.jsonl` | 2,200 | 1.5B M0 verdicts on the pool |

Prompt format (identical for M0, every arm and DPO):

````
Compiler diagnostics:
<Lean error>

Proof state:
<tactic state>

Incorrect Lean file:
```lean
<full incorrect proof file>
```

Return the corrected proof body in <proof> tags.
````

Answer format for training: `<proof>\n<body>\n</proof>` + EOS; prompt tokens are masked
(`labels = -100`). Verification compiles the whole file
(`prefix + body`) with `lake env lean --json` and rejects `sorry`, `admit`, `sorryAx`,
`axiom` and `constant`.

---

## 7. Compute cost

On one RTX 4090 (24 GB):

| stage | time |
|---|---|
| M0 SFT (160 steps, 7B) | ~8 min |
| one SFT arm (64 steps, 7B) | ~3 min |
| DPO (64 steps, 7B; reference log-probs cached) | ~10 min |
| evaluation, 799 items (7B) | ~30 min per arm |
| 1.5B M0 (160 steps) | ~5 min |
| 1.5B evaluation, 799 items | ~15 min per arm |

Lean verification is the bottleneck of the mining stage: each candidate is a separate
`lake env lean` call (~1–2 s, 18 s timeout).

---

## 8. Notes and limitations

* The confirmation set comes from the APRIL **train** split (not the official test);
  the official-test rows in `results/` are a filtered subset (285 TME / 89 LME).
* Training uses 192 roots (185 TME + 7 LME); the 799 evaluation set is all TME and
  short-proof.
* The mined target C is defined by the *first* subset that compiles in
  (block-count, mask) order, so it has a minimal-edit prior; `rand` is the control that
  separates "using the model's own proposal" from "verification".
* `B` as a positive SFT target is catastrophic (538/799), while as a DPO negative it is
  the best arm at both scales (659 at 7B, 488 at 1.5B).
* C, B and rand share the same prompt; all arms start from the same M0 and use the same
  replay data, so the only difference is the target text / objective.
