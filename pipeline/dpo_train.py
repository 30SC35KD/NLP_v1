"""DPO on (chosen = mined C, rejected = model's failed attempt B), with an NLL anchor.

Reference log-probs are computed once with the frozen M0 adapter and cached, so training
only needs one model in memory. Replay items (already tokenised) are mixed in every 4th
micro-step as plain NLL, exactly like the SFT arms.
"""
import argparse, gc, json, math, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training, get_peft_model, LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from core import HERE, MODEL, prompt, read_jsonl, write_json, sha


def encode(p, body, tok):
    ans = "<proof>\n" + body + "\n</proof>" + tok.eos_token
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    a_ids = tok(ans, add_special_tokens=False)["input_ids"]
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def logps(model, ids, labels):
    t = torch.tensor([ids], device="cuda")
    out = model(input_ids=t).logits[0].float()
    lp = F.log_softmax(out[:-1], dim=-1)
    tgt = t[0, 1:]
    lab = torch.tensor(labels[1:], device="cuda")
    keep = lab != -100
    return lp[torch.arange(lp.size(0), device="cuda")[keep], tgt[keep]].sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MODEL))
    ap.add_argument("--init", default="checkpoints/control_rebuilt")
    ap.add_argument("--labels", default="codex_src/train.jsonl")
    ap.add_argument("--replay", default="cx_replay_tokens.jsonl")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--anchor", type=float, default=0.2)
    ap.add_argument("--variant", choices=["preserve", "dual"], default="preserve")
    ap.add_argument("--seed", type=int, default=261207)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lab_rows = [json.loads(l) for l in open(HERE / args.labels)]
    pairs = []
    for rec in lab_rows:
        row = dict(rec["row"]); row.setdefault("source", "april")
        p = prompt(row, tok, "real")
        c_ids, c_lab = encode(p, rec["positive_body"], tok)
        b_ids, b_lab = encode(p, rec["negative_model"], tok)
        if max(len(c_ids), len(b_ids)) > 2048:
            continue
        pairs.append(dict(sample_id=rec["sample_id"], root_id=rec["root_id"],
                          chosen=(c_ids, c_lab), rejected=(b_ids, b_lab)))
    replay = [json.loads(l) for l in open(HERE / args.replay)]
    print("pairs", len(pairs), "replay", len(replay), flush=True)

    torch.manual_seed(args.seed); random.seed(args.seed)
    # ---- reference log-probs with the frozen M0 ----
    ref_path = HERE / f"dpo_ref_{Path(args.labels).stem}.json"
    if ref_path.exists():
        refs = json.load(open(ref_path))
    else:
        base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        m = PeftModel.from_pretrained(base, HERE / args.init)
        m.eval()
        refs = {}
        with torch.inference_mode():
            for i, r in enumerate(pairs):
                refs[r["sample_id"]] = dict(
                    chosen=float(logps(m, *r["chosen"])), rejected=float(logps(m, *r["rejected"])))
                if (i + 1) % 32 == 0:
                    print("ref", i + 1, "/", len(pairs), flush=True)
        json.dump(refs, open(ref_path, "w"))
        del m, base; gc.collect(); torch.cuda.empty_cache()
    print("reference cached", len(refs), flush=True)

    # ---- policy ----
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, HERE / args.init, is_trainable=True)
    model.config.use_cache = False; model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.01)
    rng = random.Random(args.seed)
    sched = []
    fpool = []
    for i in range(args.steps * args.accum):
        if i % 4 == 3:
            sched.append(("replay", rng.choice(replay)))
        else:
            if not fpool:
                fpool = list(pairs); rng.shuffle(fpool)
            r = fpool.pop()
            neg = "rejected"
            if args.variant == "dual" and int(sha("side:" + r["root_id"])[:8], 16) % 2 == 0:
                neg = "rejected"
            sched.append(("pair", (r, neg)))
    t0 = time.monotonic(); done = 0
    for micro, (kind, item) in enumerate(sched):
        if kind == "replay":
            ids = item["input_ids"][-2048:]; labs = item["labels"][-2048:]
            loss = -logps(model, ids, labs)
        else:
            r, neg = item
            ref = refs[r["sample_id"]]
            lc = logps(model, *r["chosen"]); lb = logps(model, *r["rejected"])
            gap = (lc - ref["chosen"]) - (lb - ref["rejected"])
            loss = -F.logsigmoid(args.beta * gap) + args.anchor * (-lc)
        (loss / args.accum).backward()
        done += 1
        if done % args.accum:
            continue
        step = done // args.accum
        lr = args.lr * min(1.0, step / 6) * 0.5 * (1 + math.cos(math.pi * max(0, step - 6) / max(1, args.steps - 6)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == args.steps:
            print(f"{args.name} {json.dumps(dict(step=step, loss=float(loss.detach()), lr=lr, elapsed=time.monotonic()-t0, peak_gb=torch.cuda.max_memory_allocated()/1e9))}", flush=True)
    out = HERE / "checkpoints" / args.name
    model.save_pretrained(out)
    print("TRAIN_COMPLETE", args.name, flush=True)


if __name__ == "__main__":
    main()
