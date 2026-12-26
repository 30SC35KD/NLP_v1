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
def boot(d, iters=20000, seed=5):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
pool = "ot_tme_view"
m0 = load("m0_ot_tme_view")
names = [n for n in ("cxa_C_ot_tme_view", "cxa_gold_ot_tme_view", "m0_retry_ot_tme_view") if load(n)]
print(f"official TME test view: n={len(m0)}, M0 first attempt = {sum(m0.values())}")
fails = [k for k in m0 if not m0[k]]
print(f"M0 failures: {len(fails)}")
for n in names:
    d = load(n)
    u = {k: m0[k] or d[k] for k in m0}
    fixed = sum(1 for k in fails if d[k])
    dl = {k: int(u[k]) - int(m0[k]) for k in u}
    obs, lo, hi = boot(dl)
    print(f"  M0 -> {n:24s} alone={sum(d.values()):3d}/{len(d)} cascade={sum(u.values()):3d} "
          f"gain={obs*100:+6.2f}pp CI=[{lo*100:+6.2f},{hi*100:+6.2f}] fixes={fixed}/{len(fails)}")
if "cxa_C_ot_tme_view" in names:
    c = load("cxa_C_ot_tme_view"); g = load("cxa_gold_ot_tme_view")
    ua = {k: m0[k] or c[k] for k in m0}
    ub = {k: m0[k] or g[k] for k in m0}
    ob = sum(1 for k in ua if ub[k] and not ua[k]); oa = sum(1 for k in ua if ua[k] and not ub[k])
    print(f"  cascade C vs cascade gold: only_gold={ob} only_C={oa} p={mcnemar(ob,oa):.3f}")
