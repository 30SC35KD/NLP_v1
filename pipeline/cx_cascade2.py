"""Fair cascade comparison on the frozen 799.

All arms see the SAME prompt (error + proof state + incorrect file) and decode greedily
on the original input; the M0 retry baselines use sampled decoding because greedy is
deterministic (a second greedy attempt would reproduce the first).

Cascade = first attempt (M0, greedy) then one more attempt by arm X, keeping the first
verified answer. With deterministic decoding this equals the union of the two runs.
"""
import json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(n):
    p = HERE / f"{n}.verified.jsonl"
    if not p.exists():
        return None
    return {json.loads(l)["sample_id"]: bool(json.loads(l).get("ok")) for l in open(p)}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(d, iters=20000, seed=11):
    rng = random.Random(seed)
    v = [float(x) for x in d.values()]
    n = len(v)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(v) / n, s[int(0.025 * iters)], s[int(0.975 * iters) - 1]


def union(*ds):
    keys = set(ds[0])
    for d in ds[1:]:
        keys &= set(d)
    return {k: any(d[k] for d in ds) for k in keys}


def main():
    m0 = load("cx2_m0")
    arms = {}
    for n in ("cxa_C", "cxa_gold", "cxa_rand", "cxa_B", "m0_retry", "m0_retry2"):
        d = load(n)
        if d:
            arms[n] = d
    fails = [k for k in m0 if not m0[k]]
    print(f"M0 greedy first attempt: {sum(m0.values())}/{len(m0)}  (failures {len(fails)})")
    print(f"\n{'cascade':24s} {'attempts':>8s} {'passed':>7s} {'gain':>9s} {'CI95':>18s} {'fixes/fail':>12s}")
    rows = []
    for n, d in arms.items():
        u = union(m0, d)
        att = 2
        dlt = {k: int(u[k]) - int(m0[k]) for k in u}
        obs, lo, hi = boot(dlt)
        fixed = sum(1 for k in fails if d[k])
        print(f"M0 -> {n:18s} {att:8d} {sum(u.values()):7d} {obs*100:+8.2f}pp "
              f"[{lo*100:+6.2f},{hi*100:+6.2f}] {fixed:5d}/{len(fails)}")
        rows.append((n, u, fixed))
    if "m0_retry" in arms and "m0_retry2" in arms:
        u3 = union(m0, arms["m0_retry"], arms["m0_retry2"])
        fixed = sum(1 for k in fails if arms["m0_retry"][k] or arms["m0_retry2"][k])
        dlt = {k: int(u3[k]) - int(m0[k]) for k in u3}
        obs, lo, hi = boot(dlt)
        print(f"M0 -> retry x2 (K=3)     {3:8d} {sum(u3.values()):7d} {obs*100:+8.2f}pp "
              f"[{lo*100:+6.2f},{hi*100:+6.2f}] {fixed:5d}/{len(fails)}")
        base = union(m0, arms["m0_retry"])
        print("\npaired vs M0+one resample (same budget as a 2-shot cascade):")
        for n, u, _ in rows:
            if n == "m0_retry":
                continue
            ob = sum(1 for k in u if base[k] and not u[k])
            oa = sum(1 for k in u if u[k] and not base[k])
            dlt = {k: int(u[k]) - int(base[k]) for k in u}
            obs, lo, hi = boot(dlt)
            print(f"  {n:16s} only_base={ob:3d} only_arm={oa:3d} delta={obs*100:+6.2f}pp "
                  f"CI=[{lo*100:+6.2f},{hi*100:+6.2f}] p={mcnemar(ob,oa):.4f}")


if __name__ == "__main__":
    main()
