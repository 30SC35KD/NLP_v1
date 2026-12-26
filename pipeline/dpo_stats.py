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
def boot(d, iters=20000, seed=19):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
m0 = load("cx2_m0")
arms = {n: load(n) for n in ("cxa_C", "cxa_gold", "dpo_cb", "cxa_rand", "cxa_B") if load(n)}
fails = [k for k in m0 if not m0[k]]
print(f"{'arm':10s} {'alone':>6s} {'vs M0':>10s} {'CI95':>17s} {'p':>9s} {'cascade':>8s} {'fix/191':>8s}")
for n, d in arms.items():
    dlt = {k: int(d[k]) - int(m0[k]) for k in d}
    obs, lo, hi = boot(dlt)
    ob = sum(1 for k in d if m0[k] and not d[k]); oa = sum(1 for k in d if d[k] and not m0[k])
    u = {k: m0[k] or d[k] for k in m0}
    print(f"{n:10s} {sum(d.values()):6d} {obs*100:+9.2f}pp [{lo*100:+6.2f},{hi*100:+6.2f}] "
          f"{mcnemar(ob,oa):9.2e} {sum(u.values()):8d} {sum(1 for k in fails if d[k]):8d}")
print("\nhead to head vs C:")
for n in ("dpo_cb", "cxa_gold"):
    a, b = arms["cxa_C"], arms[n]
    keys = sorted(a)
    ob = sum(1 for k in keys if a[k] and not b[k]); oa = sum(1 for k in keys if b[k] and not a[k])
    d = {k: int(b[k]) - int(a[k]) for k in keys}
    obs, lo, hi = boot(d)
    print(f"  {n:10s} vs C: only_C={ob:3d} only_arm={oa:3d} delta={obs*100:+6.2f}pp "
          f"CI=[{lo*100:+6.2f},{hi*100:+6.2f}] p={mcnemar(ob,oa):.4f}")
print("\ncascade head to head (vs M0+C):")
uC = {k: m0[k] or arms["cxa_C"][k] for k in m0}
for n in ("dpo_cb",):
    u = {k: m0[k] or arms[n][k] for k in m0}
    ob = sum(1 for k in uC if uC[k] and not u[k]); oa = sum(1 for k in uC if u[k] and not uC[k])
    print(f"  M0+C({sum(uC.values())}) vs M0+{n}({sum(u.values())}): only_C={ob} only_dpo={oa} p={mcnemar(ob,oa):.4f}")
