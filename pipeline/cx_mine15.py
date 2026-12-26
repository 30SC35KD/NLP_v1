"""Mine C targets from two failed proofs (A = original, B = M0 attempt).

Same algorithm as the pilot, but it records the COMPLETE menu (every subset's Lean
verdict), not just the first success -- that is what the ordering-leakage analysis needs.
"""
import json, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from core import (HERE, compile_source, unsafe_body, read_jsonl, write_jsonl, write_json, sha)

TOKEN = r"\s+|[\w']+(?:\.[\w']+)*|[^\w\s]"
KMIN, KMAX = 2, 4
TIMEOUT = 18


def mine(r, v):
    """One (pool row, M0 verdict) -> menu of subset outcomes."""
    out = dict(sample_id=r["sample_id"], root_id=r["root_id"], error_type=r["error_type"],
               found=False, status="ineligible", k=None)
    if v.get("status") != "lean_fail" or not v.get("reply"):
        return out
    m = re.search(r"<proof>(.*?)</proof>", v["reply"], re.S)
    if not m:
        return out
    bbody = m.group(1).strip("\n")
    if not bbody or unsafe_body(bbody):
        return out
    a = re.findall(TOKEN, r["bad_body"])
    b = re.findall(TOKEN, bbody)
    ops = [o for o in __import__("difflib").SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if o[0] != "equal"]
    k = len(ops)
    out["k"] = k
    if not (KMIN <= k <= KMAX):
        return out
    orig = compile_source(r["prefix"] + "\n" + r["bad_body"] + "\n", TIMEOUT)
    if orig["status"] != "lean_fail":
        return dict(out, status="original_" + orig["status"])
    menu = []
    for mask in sorted(range(1, (1 << k) - 1), key=lambda x: (x.bit_count(), x)):
        body, end = [], 0
        for i, (_, lo, hi, nlo, nhi) in enumerate(ops):
            body += a[end:lo]
            body += b[nlo:nhi] if mask & (1 << i) else a[lo:hi]
            end = hi
        child = "".join(body + a[end:])
        if unsafe_body(child):
            menu.append(dict(mask=mask, status="unsafe"))
            continue
        verdict = compile_source(r["prefix"] + "\n" + child + "\n", TIMEOUT)
        menu.append(dict(mask=mask, status=verdict["status"], ok=bool(verdict["ok"])))
        if verdict["ok"]:
            target = dict(sample_id=r["sample_id"], root_id=r["root_id"], error_type=r["error_type"],
                          row=r, positive_body=child, negative_original=r["bad_body"],
                          negative_model=bbody, k=k, mask=mask, reference_used=False)
            return dict(out, found=True, status="pass", target=target, menu=menu)
    return dict(out, status="no_verified_subset", menu=menu)


def main():
    pool = read_jsonl(HERE / "cx_pool.jsonl")
    verds = {v["sample_id"]: v for v in read_jsonl(HERE / "m15x_pool.verified.jsonl")}
    path = HERE / "mine15x_outcomes.jsonl"
    done = {json.loads(l)["sample_id"]: json.loads(l) for l in path.open()} if path.exists() else {}
    todo = [r for r in pool if r["sample_id"] not in done]
    with ThreadPoolExecutor(max_workers=8) as ex:
        jobs = {ex.submit(mine, r, verds.get(r["sample_id"], {})): r for r in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            v = job.result()
            with path.open("a") as f:
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
            done[v["sample_id"]] = v
            if i % 32 == 0:
                print("MINE", i, "/", len(todo), "found", sum(x["found"] for x in done.values()), flush=True)
    labels = [v["target"] for v in done.values() if v["found"]]
    labels.sort(key=lambda r: sha("tth:" + r["root_id"]))
    write_jsonl(HERE / "labels15x.jsonl", labels)
    ok = sum(1 for v in done.values() if v["found"])
    stats = dict(pool=len(pool), m0_failed=sum(1 for x in verds.values() if x.get("status") != "pass"),
                 eligible_k=sum(1 for v in done.values() if v["k"] and KMIN <= v["k"] <= KMAX),
                 mined=ok, coverage=ok / max(len(pool), 1),
                 k_dist=dict(sorted(Counter(str(v["k"]) for v in done.values()).items())),
                 status=dict(Counter(v["status"] for v in done.values())))
    write_json(HERE / "mine15x_manifest.json", stats)
    print("TTH_MINE", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
