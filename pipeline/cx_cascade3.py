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
def boot(d, iters=20000, seed=3):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
m0 = load("cx2_m0")
arms = {n: load(n) for n in ("cxa_C", "cxa_gold", "m0_retry", "m0_retry2", "m0_hist_full") if load(n)}
un = {n: {k: m0[k] or d[k] for k in m0} for n, d in arms.items()}
base = un.get("m0_retry")
print("cascade vs M0+resample (same 2-generation budget):")
for n, u in un.items():
    if n == "m0_retry": continue
    ob = sum(1 for k in u if base[k] and not u[k]); oa = sum(1 for k in u if u[k] and not base[k])
    d = {k: int(u[k]) - int(base[k]) for k in u}
    obs, lo, hi = boot(d)
    print(f"  {n:14s} only_retry={ob:3d} only_arm={oa:3d} delta={obs*100:+6.2f}pp "
          f"CI=[{lo*100:+6.2f},{hi*100:+6.2f}] p={mcnemar(ob,oa):.2e}")
# 3-attempt unions
if "m0_retry2" in arms:
    u3 = {k: m0[k] or arms["m0_retry"][k] or arms["m0_retry2"][k] for k in m0}
    print(f"\n3 x M0 (greedy + 2 resamples): {sum(u3.values())}")
    for n in ("cxa_C", "cxa_gold"):
        if n not in un: continue
        ob = sum(1 for k in un[n] if u3[k] and not un[n][k]); oa = sum(1 for k in un[n] if un[n][k] and not u3[k])
        print(f"  3xM0 vs M0+{n}: only_3xM0={ob} only_{n}={oa} p={mcnemar(ob,oa):.2e}")
# overlap of fixed sets on M0 failures
fails = [k for k in m0 if not m0[k]]
sets = {n: {k for k in fails if d[k]} for n, d in arms.items()}
sets["C"] = {k for k in fails if arms["cxa_C"][k]}
print("\nfixed sets on the 191 M0 failures:")
for n, s in sets.items():
    print(f"  {n:14s} {len(s)}")
print("  retry∩C =", len(sets["m0_retry"] & sets["C"]), " | only C =", len(sets["C"] - sets["m0_retry"]),
      " | only retry =", len(sets["m0_retry"] - sets["C"]))
