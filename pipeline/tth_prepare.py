"""Server-side prepare: filter, tokenise (7B tokenizer), and freeze the TME+THME split.

Inputs (uploaded): data/{tme,thme}_train_sub.jsonl, data/{tme,thme}_val_sub.jsonl,
                   data/{tme,thme}_test_all.jsonl
Outputs: m0_train_tokens.jsonl (5k+5k), mining_pool.jsonl (1k+1k), dev_tokens.jsonl (120+120),
         test_tokens.jsonl (all filtered), split_manifest.json
"""
import hashlib, json, random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import HERE, MODEL, prepare_pair, training_item, write_json, write_jsonl
from transformers import AutoTokenizer

D = HERE / "data"
MAXLEN, SEED = 1536, 261207
QUOTA = dict(m0=5000, pool=1000, dev=120)


def rows_of(names):
    for name in names:
        path = D / name
        if not path.exists():
            raise SystemExit("missing " + str(path))
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            et = (r.get("error_type") or "").lower()
            if et in ("tme", "thme"):
                yield dict(bad=r["incorrect_proof"], good=r["correct_proof"],
                           error=r.get("error") or "",
                           state=(r.get("state_at_error") or r.get("state_before") or "").strip(),
                           error_type=et, source=r.get("source", ""), split=r.get("split", ""))


def process(rows, tok, want_per_type, blocked, stop_when_full=True, dedupe_self=True):
    out, drops = [], Counter()
    got = Counter()
    seen_self = set()
    for r in rows:
        if stop_when_full and got["tme"] >= want_per_type and got["thme"] >= want_per_type:
            break
        if not r["error"]:
            drops["no_error"] += 1
            continue
        try:
            p = prepare_pair(r)
        except ValueError as e:
            drops[str(e)] += 1
            continue
        root = hashlib.sha256(p["good"].encode()).hexdigest()
        if root in blocked or (dedupe_self and root in seen_self):
            drops["root_already_used"] += 1
            continue
        p["sample_id"] = hashlib.sha256((p["bad"] + r["error_type"]).encode()).hexdigest()[:32]
        p["root_id"] = root
        p["source"] = r.get("source", "april")
        item = training_item(p, tok, MAXLEN)
        if item is None:
            drops["over_%d" % MAXLEN] += 1
            continue
        if got[p["error_type"]] >= want_per_type:
            continue
        got[p["error_type"]] += 1
        seen_self.add(root)
        p["_item"] = item
        out.append(p)
    return out, drops, got


def dump_tokens(name, rows):
    write_jsonl(HERE / f"{name}_tokens.jsonl",
                [dict(sample_id=r["sample_id"], root_id=r["root_id"], error_type=r["error_type"],
                      input_ids=r["_item"]["input_ids"], labels=r["_item"]["labels"]) for r in rows])


def dump_text(name, rows):
    keys = ("sample_id", "root_id", "error_type", "prefix", "bad", "bad_body", "good_body",
            "error", "state")
    write_jsonl(HERE / f"{name}.jsonl", [{k: r[k] for k in keys} for r in rows])


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    rng = random.Random(SEED)
    tr = list(rows_of(["tme_train_big.jsonl", "thme_train_big.jsonl"]))
    rng.shuffle(tr)
    va = list(rows_of(["tme_val_sub.jsonl", "thme_val_sub.jsonl"]))
    te = list(rows_of(["tme_test_all.jsonl", "thme_test_all.jsonl"]))
    print("raw:", len(tr), len(va), len(te), flush=True)
    used = set()
    m0, d0, g0 = process(tr, tok, QUOTA["m0"], used)
    used.update(r["root_id"] for r in m0)
    print("m0", len(m0), dict(g0), dict(d0.most_common(4)), flush=True)
    pool, dp, gp = process(tr, tok, QUOTA["pool"], used)
    used.update(r["root_id"] for r in pool)
    train_roots = set(used)
    print("pool", len(pool), dict(gp), dict(dp.most_common(4)), flush=True)
    dev, dd, gd = process(va, tok, QUOTA["dev"], train_roots)
    print("dev", len(dev), dict(gd), dict(dd.most_common(4)), flush=True)
    test, dt, gt = process(te, tok, 10 ** 9, train_roots, stop_when_full=False, dedupe_self=False)
    print("test", len(test), dict(gt), dict(dt.most_common(4)), flush=True)

    roots = lambda rs: {r["root_id"] for r in rs}
    assert not (roots(m0) & roots(pool)), "m0/pool overlap"
    assert not (roots(m0 + pool) & roots(dev)), "train/dev overlap"
    assert not (roots(m0 + pool) & roots(test)), "train/test overlap"
    print("test unique roots", len(roots(test)), flush=True)

    dump_tokens("m0_train", m0)
    dump_text("mining_pool", pool)
    dump_tokens("dev", dev)
    dump_tokens("test", test)
    dump_text("dev_view", dev)
    dump_text("test_view", test)
    man = dict(sizes=dict(m0_train=len(m0), mining_pool=len(pool), dev=len(dev), test=len(test)),
               by_type=dict(m0_train=dict(Counter(r["error_type"] for r in m0)),
                            mining_pool=dict(Counter(r["error_type"] for r in pool)),
                            dev=dict(Counter(r["error_type"] for r in dev)),
                            test=dict(Counter(r["error_type"] for r in test))),
               drops=dict(m0=dict(d0), pool=dict(dp), dev=dict(dd), test=dict(dt)),
               max_len=MAXLEN, seed=SEED,
               rule="TME+THME; self-contained; one named theorem; identical prefix; safe gold; "
                    "tactic proof; prompt+answer<=1536; root dedup; train/eval root-disjoint")
    write_json(HERE / "split_manifest.json", man)
    print("TTH_SPLITS", json.dumps(man["sizes"]), json.dumps(man["by_type"]), flush=True)


if __name__ == "__main__":
    main()
