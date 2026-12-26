import json, re, difflib
from pathlib import Path
HERE = Path(__file__).resolve().parent
TOKEN = r"\s+|[\w']+(?:\.[\w']+)*|[^\w\s]"
PROOF = re.compile(r"<proof>(.*?)</proof>", re.S)
def body(r):
    m = PROOF.search(r or ""); return m.group(1).strip("\n") if m else ""
def load(n):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(HERE / f"{n}.verified.jsonl")}
m0 = load("cx2_m0")
for n in ("cxa_C", "cxa_gold"):
    s = load(n)
    keys = sorted(set(m0) & set(s))
    same = sum(1 for k in keys if body(m0[k]["reply"]) == body(s[k]["reply"]))
    fails = [k for k in keys if not m0[k]["ok"]]
    same_f = sum(1 for k in fails if body(m0[k]["reply"]) == body(s[k]["reply"]))
    # on M0 failures that the student fixes: how different is the student from M0?
    fixed = [k for k in fails if s[k]["ok"]]
    def d(a, b):
        sa, sb = re.findall(TOKEN, a), re.findall(TOKEN, b)
        sm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
        return sum(max(len(sa[i1:i2]), len(sb[j1:j2])) for t,i1,i2,j1,j2 in sm.get_opcodes() if t!="equal")
    dd = [d(body(m0[k]["reply"]), body(s[k]["reply"])) for k in fixed]
    print(f"{n}: identical-to-M0 {same}/{len(keys)} ({same/len(keys)*100:.1f}%) | "
          f"M0fail identical {same_f}/{len(fails)} | fixed {len(fixed)}, "
          f"mean dist to M0 on fixed {sum(dd)/max(len(dd),1):.1f}")
