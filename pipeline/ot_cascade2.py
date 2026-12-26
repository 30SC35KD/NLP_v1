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
m0 = load("m0_ot_tme_view")
cas = {}
for n in ("cxa_C_ot_tme_view", "cxa_gold_ot_tme_view", "m0_retry_ot_tme_view",
          "m0_retry_ot2_tme_view", "m0_hist_ot_full"):
    d = load(n)
    if d:
        cas[n] = {k: m0[k] or d[k] for k in m0}
for n, u in cas.items():
    print(f"{n:28s} cascade={sum(u.values()):3d}/{len(u)}")
base = cas.get("m0_retry_ot_tme_view")
if base:
    print("\nvs M0+resample:")
    for n, u in cas.items():
        if n == "m0_retry_ot_tme_view": continue
        ob = sum(1 for k in u if base[k] and not u[k]); oa = sum(1 for k in u if u[k] and not base[k])
        print(f"  {n:28s} only_retry={ob:2d} only_arm={oa:2d} p={mcnemar(ob,oa):.3f}")
if "m0_retry_ot_tme_view" in cas and "m0_retry_ot2_tme_view" in cas:
    u3 = {k: m0[k] or cas["m0_retry_ot_tme_view"][k] or cas["m0_retry_ot2_tme_view"][k] for k in m0}
    print(f"\n3 x M0 (greedy + 2 resamples): {sum(u3.values())}")
    for n in ("cxa_C_ot_tme_view", "m0_hist_ot_full"):
        if n in cas:
            ob = sum(1 for k in cas[n] if u3[k] and not cas[n][k]); oa = sum(1 for k in cas[n] if cas[n][k] and not u3[k])
            print(f"  3xM0 vs {n}: only_3xM0={ob} only_arm={oa} p={mcnemar(ob,oa):.3f}")
