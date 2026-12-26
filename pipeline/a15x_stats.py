"""1.5B four-arm + cascade analysis."""
import json, math, random, sys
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
def boot(d, iters=20000, seed=13):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
base = load("a15x_m0")
arms = {n: load(n) for n in ("a15x_C", "a15x_gold", "a15x_rand", "a15x_B", "a15x_retry") if load(n)}
fails = [k for k in base if not base[k]]
print(f"1.5B M0: {sum(base.values())}/{len(base)}  failures {len(fails)}")
print(f"{'arm':12s} {'alone':>6s} {'rate':>7s} {'vs M0':>9s} {'CI95':>17s} {'p':>9s} {'cascade':>8s} {'fix/{}'.format(len(fails)):>9s}")
for n, d in arms.items():
    dlt = {k: int(d[k]) - int(base[k]) for k in d}
    obs, lo, hi = boot(dlt)
    ob = sum(1 for k in d if base[k] and not d[k]); oa = sum(1 for k in d if d[k] and not base[k])
    u = {k: base[k] or d[k] for k in base}
    print(f"{n:12s} {sum(d.values()):6d} {sum(d.values())/len(d)*100:6.1f}% {obs*100:+8.2f}pp "
          f"[{lo*100:+6.2f},{hi*100:+6.2f}] {mcnemar(ob,oa):9.2e} {sum(u.values()):8d} "
          f"{sum(1 for k in fails if d[k]):9d}")
