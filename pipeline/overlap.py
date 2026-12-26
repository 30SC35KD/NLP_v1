import json, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent
CX = H

def load(p):
    return [json.loads(l) for l in open(p)]

def keys(rows, sid="sample_id", rid="root_id", bad=None):
    s = {r[sid] for r in rows if sid in r}
    r = {r[rid] for r in rows if rid in r}
    b = {hashlib.sha256(r[bad].encode()).hexdigest() for r in rows if bad and bad in r} if bad else set()
    return s, r, b

ev = load(H / "cx_eval_view.jsonl")
print("EVAL 799:", len(ev))
s_ev, r_ev, b_ev = keys(ev, bad="bad")
print("  unique sample_id", len(s_ev), "root_id", len(r_ev))
# prefix 哈希：同一 theorem 的不同错误版本会共享 prefix
p_ev = {hashlib.sha256(r["prefix"].strip().encode()).hexdigest() for r in ev}
print("  unique prefix", len(p_ev))

sources = {
    "train 192 (labels)": (H / "codex_src/train.jsonl", "sample_id", "root_id", "bad"),
    "replay 64": (H / "codex_src/replay.jsonl", "sample_id", "root_id", "bad"),
    "M0 train_source 4128": (CX / "train_source.jsonl", "sample_id", "root_id", "bad"),
    "mining pool 2200": (H / "cx_pool.jsonl", "sample_id", "root_id", "bad"),
}
for name, (p, sid, rid, bad) in sources.items():
    if not p.exists():
        print(name, "MISSING", p); continue
    rows = load(p)
    s, r, b = keys(rows, sid, rid, bad)
    pp = {hashlib.sha256(x["prefix"].strip().encode()).hexdigest() for x in rows if "prefix" in x}
    print(f"{name:24s} n={len(rows):5d} | sid∩={len(s & s_ev):3d} root∩={len(r & r_ev):3d} "
          f"bad_text∩={len(b & b_ev):3d} prefix∩={len(pp & p_ev):3d}")
