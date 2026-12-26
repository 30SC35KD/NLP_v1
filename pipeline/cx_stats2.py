"""Paired comparison across arms on the frozen 799 (all unique roots -> item-level paired tests)."""
import json, sys, random, math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    out = {}
    for l in open(HERE / f"{name}.verified.jsonl"):
        r = json.loads(l)
        out[r["sample_id"]] = bool(r.get("ok"))
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(d, iters=20000, seed=261212):
    rng = random.Random(seed)
    keys = list(d)
    diffs = [float(d[k]) for k in keys]
    n = len(diffs)
    obs = sum(diffs) / n
    stats = []
    for _ in range(iters):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        stats.append(s / n)
    stats.sort()
    return obs, stats[int(0.025 * iters)], stats[int(0.975 * iters) - 1]


def main():
    names = sys.argv[1:] or ["cx2_m0", "cxa_C", "cxa_gold", "cxa_B", "cxa_rand"]
    data = {}
    for n in names:
        try:
            data[n] = load(n)
        except FileNotFoundError:
            print(f"missing {n}")
    order = [n for n in names if n in data]
    print("arm            passed/total   rate")
    for n in order:
        v = data[n]
        print(f"{n:14s} {sum(v.values()):5d}/{len(v):<6d} {sum(v.values())/len(v)*100:6.2f}%")
    base = order[0]
    print("\npaired vs", base, "(b = only base pass, c = only arm pass)")
    for n in order[1:]:
        a, b = data[base], data[n]
        keys = sorted(set(a) & set(b))
        t = {k: 1 for k in keys if a[k] and b[k]}
        only_base = sum(1 for k in keys if a[k] and not b[k])
        only_arm = sum(1 for k in keys if b[k] and not a[k])
        d = {k: (int(b[k]) - int(a[k])) for k in keys}
        obs, lo, hi = boot_ci(d)
        p = mcnemar_exact(only_base, only_arm)
        print(f"{n:14s} b={only_base:3d} c={only_arm:3d} delta={obs*100:+6.2f}pp "
              f"CI95=[{lo*100:+6.2f},{hi*100:+6.2f}] p={p:.4f}")
    if len(order) > 2:
        print("\npaired vs C (cxa_C)")
        for n in order:
            if n in (base, "cxa_C"):
                continue
            a, b = data["cxa_C"], data[n]
            keys = sorted(set(a) & set(b))
            ob = sum(1 for k in keys if a[k] and not b[k])
            oa = sum(1 for k in keys if b[k] and not a[k])
            d = {k: (int(b[k]) - int(a[k])) for k in keys}
            obs, lo, hi = boot_ci(d)
            print(f"{n:14s} b={ob:3d} c={oa:3d} delta={obs*100:+6.2f}pp "
                  f"CI95=[{lo*100:+6.2f},{hi*100:+6.2f}] p={mcnemar_exact(ob,oa):.4f}")


if __name__ == "__main__":
    main()
