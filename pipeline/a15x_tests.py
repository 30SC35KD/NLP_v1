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
def boot(d, iters=20000, seed=17):
    rng = random.Random(seed); v = [float(x) for x in d.values()]; n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v)/n, s[int(.025*iters)], s[int(.975*iters)-1]
m0 = load("a15x_m0")
arms = {n: load(n) for n in ("a15x_C", "a15x_gold", "a15x_retry", "a15x_B", "a15x_rand")}
fails = [k for k in m0 if not m0[k]]
cas = {n: {k: m0[k] or d[k] for k in m0} for n, d in arms.items()}
def test(a, b, label):
    ob = sum(1 for k in a if a[k] and not b[k]); oa = sum(1 for k in a if b[k] and not a[k])
    d = {k: int(b[k]) - int(a[k]) for k in a}
    obs, lo, hi = boot(d)
    print(f"{label:34s} only_first={ob:3d} only_second={oa:3d} delta={obs*100:+6.2f}pp "
          f"CI=[{lo*100:+6.2f},{hi*100:+6.2f}] p={mcnemar(ob,oa):.4f}")
print("single-shot:")
test(arms["a15x_gold"], arms["a15x_C"], "gold vs C")
print("\ncascade:")
test(cas["a15x_retry"], cas["a15x_C"], "retry vs C")
test(cas["a15x_gold"], cas["a15x_C"], "gold vs C")
test(cas["a15x_B"], cas["a15x_C"], "B vs C")
test(cas["a15x_rand"], cas["a15x_C"], "rand vs C")
print("\nfix overlap on the 338 M0 failures:")
fs = {n: {k for k in fails if d[k]} for n, d in arms.items()}
for n, s in fs.items():
    print(f"  {n:12s} {len(s):3d}  ∩C={len(s & fs['a15x_C'])}")
