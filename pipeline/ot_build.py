import json, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from core import prepare_pair, write_json, write_jsonl

HERE = Path(__file__).resolve().parent
RAW = HERE / "ot_raw"
TX = ("sample_id", "root_id", "error_type", "prefix", "bad", "bad_body", "good_body",
      "error", "state")
h = lambda t: hashlib.sha256(t.encode()).hexdigest()

man = {}
for name in ("tme", "lme"):
    rows = [json.loads(l) for l in open(RAW / f"{name}_test.jsonl")]
    out, drops = [], {"prepare": 0}
    for r in rows:
        rec = dict(sample_id=h(r["incorrect_proof"]), root_id=h(r["correct_proof"]),
                   error_type=r["error_type"], bad=r["incorrect_proof"],
                   good=r["correct_proof"], source="april",
                   error=r.get("error", ""), state="")
        try:
            rec = prepare_pair(rec)
        except ValueError:
            drops["prepare"] += 1
            continue
        out.append({k: rec.get(k, "") for k in TX})
    write_jsonl(HERE / f"ot_{name}_view.jsonl", out)
    man[name] = dict(raw=len(rows), kept=len(out), drops=drops)
    print(name, man[name], flush=True)
write_json(HERE / "ot_manifest.json", man)
print("OT_MANIFEST", json.dumps(man))
