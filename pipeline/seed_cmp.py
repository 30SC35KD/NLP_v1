import json, math, random
from pathlib import Path
H = Path(__file__).resolve().parent
def load(n):
    p = H / f"{n}.verified.jsonl"
    return {json.loads(l)["sample_id"]: bool(json.loads(l).get("ok")) for l in open(p)} if p.exists() else None
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
m0 = load("cx2_m0")
fails = [k for k in m0 if not m0[k]]
for n in ("cxa_C", "cxa_C_s2", "m0_hist_full", "m0_retry"):
    d = load(n)
    if not d: continue
    u = {k: m0[k] or d[k] for k in m0}
    print(f"{n:14s} alone={sum(d.values()):3d}  cascade={sum(u.values()):3d}  fixes={sum(1 for k in fails if d[k]):3d}/{len(fails)}")
a, b = load("cxa_C"), load("cxa_C_s2")
keys = sorted(a)
ob = sum(1 for k in keys if a[k] and not b[k]); oa = sum(1 for k in keys if b[k] and not a[k])
print(f"\nseed1 vs seed2 single-shot: only_s1={ob} only_s2={oa} delta={sum(b.values())-sum(a.values()):+d} p={mcnemar(ob,oa):.3f}")
ua = {k: m0[k] or a[k] for k in m0}; ub = {k: m0[k] or b[k] for k in m0}
ob = sum(1 for k in keys if ua[k] and not ub[k]); oa = sum(1 for k in keys if ub[k] and not ua[k])
print(f"seed1 vs seed2 cascade:     only_s1={ob} only_s2={oa} p={mcnemar(ob,oa):.3f}")
