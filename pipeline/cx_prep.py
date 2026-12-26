"""Prepare Codex's exact pilot for replication on this machine.

Inputs (extracted from the delivery zip):
  confirmation.jsonl  799 frozen evaluation items (short TME)
  train.jsonl         192 mined C targets, with the original row and pre-tokenised item
  replay.jsonl         64 replay items, pre-tokenised

Outputs:
  cx_eval_view.jsonl      text pool for generation (same fields our generator needs)
  cx_C_tokens.jsonl       (input -> mined C)  targets
  cx_gold_tokens.jsonl    (input -> reference proof) targets, same roots
  cx_replay_tokens.jsonl  64 replay items (reuse their tokenisation verbatim)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from core import HERE, MODEL, prepare_pair, training_item, write_json, write_jsonl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SRC = Path("/home/alanliu/NLP/final-hw/NLP_v1/pipeline/codex_src")
TX = ("sample_id", "root_id", "error_type", "prefix", "bad", "bad_body", "good_body",
      "error", "state")


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    conf = [json.loads(l) for l in open(SRC / "confirmation.jsonl")]
    train = [json.loads(l) for l in open(SRC / "train.jsonl")]
    replay = [json.loads(l) for l in open(SRC / "replay.jsonl")]

    write_jsonl(HERE / "cx_eval_view.jsonl", [{k: r[k] for k in TX} for r in conf])
    print("eval items", len(conf))

    arms = {"C": []}
    drops = 0
    for rec in train:
        row = dict(rec["row"])
        row.setdefault("source", "april")
        row["good"] = row["prefix"] + "\n" + rec["positive_body"] + "\n"
        if "bad" not in row:
            row["bad"] = row["prefix"] + "\n" + row["bad_body"] + "\n"
        try:
            row = prepare_pair(row)
        except ValueError:
            drops += 1
            continue
        for arm, body in (("C", rec["positive_body"]),):
            r2 = dict(row)
            r2["good_body"] = body
            r2["good"] = row["prefix"] + "\n" + body + "\n"
            item = training_item(r2, tok, 2048)
            if item is None:
                drops += 1
                continue
            arms[arm].append(dict(sample_id=row["sample_id"], root_id=row["root_id"],
                                  error_type=row["error_type"],
                                  input_ids=item["input_ids"], labels=item["labels"]))
    n = min(len(v) for v in arms.values()) if arms["C"] else 0
    for arm, rows in arms.items():
        rows.sort(key=lambda r: r["sample_id"])
        write_jsonl(HERE / f"cx_{arm}_tokens.jsonl", rows[:n])
    # replay: their file already carries a pre-tokenised item
    rep = [dict(sample_id=r["sample_id"], root_id=r["root_id"], error_type=r["error_type"],
                input_ids=r["item"]["input_ids"], labels=r["item"]["labels"]) for r in replay]
    write_jsonl(HERE / "cx_replay_tokens.jsonl", rep)
    write_json(HERE / "cx_manifest.json", dict(eval=len(conf), C=len(arms["C"]),
                                               matched=n, replay=len(rep), drops=drops))
    print("CX_PREP", json.dumps(dict(eval=len(conf), C=len(arms["C"]),
                                     matched=n, replay=len(rep), drops=drops)), flush=True)


if __name__ == "__main__":
    main()
