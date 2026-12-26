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
def boot(d, iters=20000, seed=23):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
m0 = load("a15x_m0")
arms = {n: load(n) for n in ("a15x_C", "a15x_gold", "a15x_dpo", "a15x_rand", "a15x_B", "a15x_retry") if load(n)}
fails = [k for k in m0 if not m0[k]]
print(f"{'arm':12s} {'alone':>6s} {'vs M0':>10s} {'CI95':>17s} {'p':>9s} {'cascade':>8s} {'fix/338':>8s}")
for n, d in arms.items():
    dlt = {k: int(d[k]) - int(m0[k]) for k in d}
    obs, lo, hi = boot(dlt)
    ob = sum(1 for k in d if m0[k] and not d[k]); oa = sum(1 for k in d if d[k] and not m0[k])
    u = {k: m0[k] or d[k] for k in m0}
    print(f"{n:12s} {sum(d.values()):6d} {obs*100:+9.2f}pp [{lo*100:+6.2f},{hi*100:+6.2f}] "
          f"{mcnemar(ob,oa):9.2e} {sum(u.values()):8d} {sum(1 for k in fails if d[k]):8d}")
print("\nhead to head (single-shot):")
for n in ("a15x_C", "a15x_gold"):
    a, b = arms[n], arms["a15x_dpo"]
    keys = sorted(a)
    ob = sum(1 for k in keys if a[k] and not b[k]); oa = sum(1 for k in keys if b[k] and not a[k])
    print(f"  {n} vs dpo: only_{n.split('_')[1]}={ob:3d} only_dpo={oa:3d} p={mcnemar(ob,oa):.4f}")
print("\ncascade head to head:")
uC = {k: m0[k] or arms["a15x_C"][k] for k in m0}
uG = {k: m0[k] or arms["a15x_gold"][k] for k in m0}
uD = {k: m0[k] or arms["a15x_dpo"][k] for k in m0}
uR = {k: m0[k] or arms["a15x_retry"][k] for k in m0}
for name, u in (("C", uC), ("gold", uG), ("retry", uR)):
    ob = sum(1 for k in u if u[k] and not uD[k]); oa = sum(1 for k in uD if uD[k] and not u[k])
    print(f"  M0+{name}({sum(u.values())}) vs M0+dpo({sum(uD.values())}): only_other={ob} only_dpo={oa} p={mcnemar(ob,oa):.4f}")
