"""Behavioural analysis of the arms: pass rate, edit distance to A, target reproduction."""
import json, re, sys, difflib
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = r"\s+|[\w']+(?:\.[\w']+)*|[^\w\s]"
PROOF = re.compile(r"<proof>(.*?)</proof>", re.S)


def tok(s):
    return re.findall(TOKEN, s)


def dist(a, b):
    sa, sb = tok(a), tok(b)
    sm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
    return sum(max(len(sa[i1:i2]), len(sb[j1:j2])) for tag, i1, i2, j1, j2 in sm.get_opcodes()
               if tag != "equal")


def body(reply):
    m = PROOF.search(reply or "")
    return m.group(1).strip("\n") if m else ""


def main():
    view = {json.loads(l)["sample_id"]: json.loads(l) for l in open(HERE / "cx_eval_view.jsonl")}
    arms = sys.argv[1:] or ["cx2_m0", "cxa_C", "cxa_gold", "cxa_B", "cxa_rand"]
    print(f"{'arm':10s} {'pass':>5s} {'meanDA':>7s} {'medDA':>6s} {'meanLen':>8s} "
          f"{'passDA':>7s} {'eqC':>5s} {'eqA':>4s}")
    for a in arms:
        p = HERE / f"{a}.verified.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        ds, lens, pds = [], [], []
        eqC = eqA = npass = 0
        for r in rows:
            v = view.get(r["sample_id"])
            if v is None:
                continue
            b = body(r.get("reply", ""))
            ds.append(dist(b, v["bad_body"]))
            lens.append(len(tok(b)))
            if r.get("ok"):
                npass += 1
                pds.append(ds[-1])
                if b.strip() == v["bad_body"].strip():
                    eqA += 1
        ds_sorted = sorted(ds)
        med = ds_sorted[len(ds_sorted) // 2] if ds_sorted else 0
        print(f"{a:10s} {npass:5d} {sum(ds)/max(len(ds),1):7.1f} {med:6d} "
              f"{sum(lens)/max(len(lens),1):8.1f} "
              f"{sum(pds)/max(len(pds),1):7.1f} {'-':>5s} {eqA:4d}")


if __name__ == "__main__":
    main()
