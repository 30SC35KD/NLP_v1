import json, math, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent

def load(n):
    return {json.loads(l)["sample_id"]: bool(json.loads(l).get("ok"))
            for l in open(HERE / f"{n}.verified.jsonl")}

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

base = load("cx2_m0")
arms = {n: load(n) for n in ("cxa_C", "cxa_gold")}
un = {n: {k: base[k] or s[k] for k in base} for n, s in arms.items()}
names = list(un)
for a, b in itertools.combinations(names, 2):
    ua, ub = un[a], un[b]
    keys = sorted(set(ua) & set(ub))
    ob = sum(1 for k in keys if ua[k] and not ub[k])
    oa = sum(1 for k in keys if ub[k] and not ua[k])
    print(f"{a} vs {b}: only_{a}={ob} only_{b}={oa} p={mcnemar(ob,oa):.4f}")
# complementarity: among M0 failures, how many does each student fix?
fails = [k for k in base if not base[k]]
print("M0 fails", len(fails))
for n, s in arms.items():
    print(f"{n}: fixes {sum(1 for k in fails if s[k])}/{len(fails)} of M0 failures")
