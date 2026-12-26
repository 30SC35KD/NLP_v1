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
def boot(d, iters=20000, seed=9):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
m0 = load("cx2_m0")
fails = [k for k in m0 if not m0[k]]
arms = {n: load(n) for n in ("m0_retry", "m0_retry2", "m0_hist_full", "cxa_gold", "cxa_C") if load(n)}
cas = {}
for n, d in arms.items():
    cas[n] = {k: m0[k] or d[k] for k in m0}
cas["3xM0"] = {k: m0[k] or arms["m0_retry"][k] or arms["m0_retry2"][k] for k in m0}
print(f"{'second attempt':28s} {'attempts':>8s} {'cascade':>7s} {'fixes/191':>10s}")
for n, u in [("M0 resample", cas["m0_retry"]), ("M0 resample x2", cas["3xM0"]),
             ("M0 full-history", cas["m0_hist_full"]), ("gold student", cas["cxa_gold"]),
             ("C student (mined)", cas["cxa_C"])]:
    att = 3 if n == "M0 resample x2" else 2
    print(f"{n:28s} {att:8d} {sum(u.values()):7d} {sum(1 for k in fails if u[k]):10d}")
print("\nkey paired tests (cascade level):")
for a, b in [("cxa_C", "m0_hist_full"), ("cxa_C", "3xM0"), ("m0_hist_full", "cxa_gold")]:
    ua, ub = cas[a], cas[b]
    ob = sum(1 for k in ua if ub[k] and not ua[k]); oa = sum(1 for k in ua if ua[k] and not ub[k])
    print(f"  {a} vs {b}: only_{b}={ob} only_{a}={oa} p={mcnemar(ob,oa):.2e}")
print("\nfix sets on the 191 failures:")
for n in ("m0_retry", "m0_hist_full", "cxa_gold", "cxa_C"):
    print(f"  {n:16s} {sum(1 for k in fails if arms[n][k]):3d}   ∩C={len({k for k in fails if arms[n][k]} & {k for k in fails if arms['cxa_C'][k]})}")
allfix = {k for k in fails if arms["cxa_C"][k] or arms["m0_hist_full"][k]}
print(f"  C ∪ full-history: {len(allfix)}/191")
