"""Tokenise Codex's 4,128 control-training rows for the 1.5B M0 (same data as control_rebuilt)."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from core import HERE, MODEL, prepare_pair, training_item, write_json, write_jsonl
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parent / "train_source.jsonl"


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    rows = [json.loads(l) for l in open(SRC)]
    out, drops = [], Counter()
    for r in rows:
        row = dict(r, source=r.get("source", "april"))
        try:
            row = prepare_pair(row)
        except ValueError:
            drops["prepare"] += 1
            continue
        item = training_item(row, tok, 2048)
        if item is None:
            drops["too_long"] += 1
            continue
        out.append(dict(sample_id=row["sample_id"], root_id=row["root_id"],
                        error_type=row["error_type"], source=row.get("source", "april"),
                        input_ids=item["input_ids"], labels=item["labels"]))
    write_jsonl(HERE / "cx_train_tokens.jsonl", out)
    man = dict(raw=len(rows), kept=len(out), drops=dict(drops),
               types=dict(Counter(x["error_type"] for x in out)))
    write_json(HERE / "cx_train_manifest.json", man)
    print("CX_PREP15", json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
