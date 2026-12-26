import json, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent
def loadids(p, sid="sample_id", rid="root_id"):
    s, r = set(), set()
    for l in open(p):
        x = json.loads(l)
        s.add(x[sid]); r.add(x[rid])
    return s, r
ev_s, ev_r = loadids(H / "cx_eval_view.jsonl")
for name, f in [("tth m0_train 10k", "m0_train_tokens.jsonl"),
                ("tth mining pool 2k", "mining_pool.jsonl"),
                ("tth test 600", "test_tokens.jsonl"),
                ("tth dev 240", "dev_tokens.jsonl")]:
    p = H / f
    if not p.exists():
        print(name, "missing"); continue
    s, r = loadids(p)
    print(f"{name:22s} n={len(s):5d} sid∩={len(s & ev_s):3d} root∩={len(r & ev_r):3d}")
