"""Build the four matched arm datasets on Codex's 192 pilot roots.

Targets (same roots, same schedule, only the target text differs):
  C     the mined child proof                (already built: cx_C_tokens.jsonl)
  gold  the reference correct proof          (joined from train_source.jsonl by sample_id)
  B     the model's own failed attempt     
  rand  a random non-empty proper subset of B's edits
"""
import json
import random
import re
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from core import HERE, MODEL, prepare_pair, training_item, write_json, write_jsonl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SRC = Path("/home/alanliu/NLP/final-hw/NLP_v1/pipeline/codex_src")
TOKEN = r"\s+|[\w']+(?:\.[\w']+)*|[^\w\s]"


def rebuild(a_tokens, b_tokens, ops, mask):
    body, end = [], 0
    for i, (_, lo, hi, nlo, nhi) in enumerate(ops):
        body += a_tokens[end:lo]
        body += b_tokens[nlo:nhi] if mask & (1 << i) else a_tokens[lo:hi]
        end = hi
    return "".join(body + a_tokens[end:])


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    # gold 由本地 APRIL 原始数据按 incorrect_proof 文本匹配恢复（192/192）
    gold_map = json.load(open("/home/alanliu/NLP/final-hw/NLP_v1/pipeline/cx_gold/gold.json"))
    labels = [json.loads(l) for l in open(SRC / "train.jsonl")]
    rng = random.Random(261211)
    arms = {k: [] for k in ("C", "gold", "B", "rand")}
    drops = {"gold_missing": 0, "prepare_fail": 0, "too_long": 0}
    for rec in labels:
        row = dict(rec["row"])
        row.setdefault("source", "april")
        good_full = gold_map.get(row["sample_id"], "")
        if not good_full:
            drops["gold_missing"] += 1
            continue
        body_C = rec["positive_body"]
        body_B = rec["negative_model"]
        a = re.findall(TOKEN, row["bad_body"])
        b = re.findall(TOKEN, body_B)
        ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
               if o[0] != "equal"]
        masks = list(range(1, (1 << len(ops)) - 1)) if len(ops) >= 2 else []
        variants = {"C": body_C, "gold": None, "B": body_B,
                    "rand": rebuild(a, b, ops, rng.choice(masks)) if masks else body_B}
        for arm, body in variants.items():
            if arm == "gold":
                r2 = dict(row, source="april", good=good_full)
            else:
                r2 = dict(row, source="april",
                          good=row["prefix"] + "\n" + body + "\n")
            try:
                r2 = prepare_pair(r2)
            except (ValueError, KeyError):
                drops["prepare_fail"] += 1
                continue
            item = training_item(r2, tok, 2048)
            if item is None:
                drops["too_long"] += 1
                continue
            arms[arm].append(dict(sample_id=row["sample_id"], root_id=row["root_id"],
                                  error_type=row["error_type"],
                                  input_ids=item["input_ids"], labels=item["labels"]))
    n = min(len(v) for v in arms.values()) if all(arms.values()) else 0
    for arm, rows in arms.items():
        rows.sort(key=lambda r: r["sample_id"])
        write_jsonl(HERE / f"cxa_{arm}_tokens.jsonl", rows[:n])
    write_json(HERE / "cxa_manifest.json", dict(counts={k: len(v) for k, v in arms.items()},
                                                matched=n, drops=drops))
    print("CXA_ARMS", json.dumps(dict(counts={k: len(v) for k, v in arms.items()}, n=n)), flush=True)


if __name__ == "__main__":
    main()
