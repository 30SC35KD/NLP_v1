"""Generate M0 attempts on a pool and Lean-verify them (produces B and its verdict).

Used twice: on the mining pool (to obtain failures for mining) and on dev/test (to keep the
cascade's first attempt). Resumable, batched.
"""
import argparse, gc, json, time
from concurrent.futures import ThreadPoolExecutor
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from core import HERE, M0, MODEL, prompt, verify_reply, read_jsonl, write_jsonl, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(M0))
    ap.add_argument("--base", default=str(MODEL))
    ap.add_argument("--pool", default="mining_pool")
    ap.add_argument("--out", default="m0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--new", type=int, default=384)
    ap.add_argument("--sample", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = read_jsonl(HERE / (args.pool + ".jsonl"))
    if args.limit:
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    gen_path = HERE / (args.out + ".generations.jsonl")
    done = {}
    if gen_path.exists():
        for line in gen_path.open():
            rec = json.loads(line); done[rec["sample_id"]] = rec
    todo = [r for r in rows if r["sample_id"] not in done]
    print("pool", len(rows), "done", len(done), "todo", len(todo), flush=True)
    if todo:
        base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        model = PeftModel.from_pretrained(base, args.adapter)
        model.eval(); model.config.use_cache = True
        torch.manual_seed(args.seed)
        t0 = time.monotonic()
        for s in range(0, len(todo), args.batch):
            chunk = todo[s:s + args.batch]
            prompts = [prompt(r, tok, "real") for r in chunk]
            enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                kw = dict(max_new_tokens=args.new, pad_token_id=tok.pad_token_id,
                          eos_token_id=tok.eos_token_id, use_cache=True)
                if args.sample > 0:
                    kw.update(do_sample=True, temperature=args.sample, top_p=0.95, top_k=0)
                else:
                    kw.update(do_sample=False)
                out = model.generate(**enc, **kw)
            replies = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            with gen_path.open("a") as f:
                for r, rep in zip(chunk, replies):
                    rec = dict(sample_id=r["sample_id"], reply=rep)
                    done[rec["sample_id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = s + len(chunk)
            if n % 80 < args.batch:
                el = time.monotonic() - t0
                print(f"gen {n}/{len(todo)} {el:.0f}s {n/max(el,1):.2f}/s", flush=True)
        del model, base; gc.collect(); torch.cuda.empty_cache()

    def chk(r):
        v = verify_reply(r, done[r["sample_id"]]["reply"], mode="body")
        return dict(sample_id=r["sample_id"], root_id=r["root_id"], error_type=r["error_type"],
                    reply=done[r["sample_id"]]["reply"], status=v["status"], ok=bool(v["ok"]),
                    error=v.get("error") or "")
    with ThreadPoolExecutor(max_workers=8) as ex:
        verds = list(ex.map(chk, rows))
    write_jsonl(HERE / (args.out + ".verified.jsonl"), verds)
    from collections import Counter
    stats = dict(n=len(verds), passed=sum(v["ok"] for v in verds),
                 status=dict(Counter(v["status"] for v in verds)),
                 by_type={t: dict(n=sum(v["error_type"] == t for v in verds),
                                  passed=sum(1 for v in verds if v["error_type"] == t and v["ok"]))
                          for t in ("tme", "thme")})
    write_json(HERE / (args.out + ".summary.json"), stats)
    print("TTH_GEN", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
