"""One trainer for both stages.

M0 stage : --mode m0   --data m0_train_tokens.jsonl  --steps 1000
Arm stage: --mode arm  --targets <arm>_tokens.jsonl --replay m0_train_tokens.jsonl --steps 64
QLoRA 4-bit, LoRA r16 alpha32, AdamW, cosine, labels only on the answer.
"""
import argparse, json, math, random, time
from collections import Counter
from pathlib import Path
import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from core import HERE, sha, read_jsonl, write_json

BASES = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["m0", "arm"], required=True)
    ap.add_argument("--base", required=True, help="absolute path to the base model snapshot")
    ap.add_argument("--init", default="", help="adapter to start from (arm stage: the M0 adapter)")
    ap.add_argument("--data", default="")
    ap.add_argument("--targets", default="")
    ap.add_argument("--replay", default="")
    ap.add_argument("--replay-every", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=261207)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else (2e-4 if args.mode == "m0" else 2e-5)
    torch.manual_seed(args.seed); random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    rng = random.Random(args.seed)

    def stream(pool):
        while True:
            ix = list(range(len(pool))); rng.shuffle(ix)
            for i in ix:
                yield pool[i]
    if args.mode == "m0":
        gold = read_jsonl(HERE / args.data)
        reps = stream(gold); sched = [next(reps) for _ in range(args.steps * args.accum)]
    else:
        tg = read_jsonl(HERE / args.targets)
        rp = read_jsonl(HERE / args.replay) if args.replay else []
        t_it = stream(tg); r_it = stream(rp) if rp else None
        sched = []
        for i in range(args.steps * args.accum):
            take_r = r_it is not None and args.replay_every and i % args.replay_every == args.replay_every - 1
            sched.append(next(r_it) if take_r else next(t_it))

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    if args.init:
        model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
    else:
        from peft import get_peft_model, LoraConfig
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    logs, bs, step = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    for micro, row in enumerate(sched):
        x = torch.tensor([row["input_ids"]], device="cuda")
        y = torch.tensor([row["labels"]], device="cuda")
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=y, use_cache=False)
        (out.loss / args.accum).backward()
        bs.append(float(out.loss.detach()))
        del out, x, y
        if (micro + 1) % args.accum == 0:
            step += 1
            warm = min(1, step / max(1, args.steps // 10))
            cos = 0.5 * (1 + math.cos(math.pi * max(0, step - args.steps // 10) /
                                      max(1, args.steps - args.steps // 10)))
            lr_now = lr * warm * cos
            for g in opt.param_groups:
                g["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            rec = dict(step=step, loss=sum(bs)/len(bs), lr=lr_now,
                       elapsed=time.monotonic()-t0, peak_gb=torch.cuda.max_memory_reserved()/1e9)
            logs.append(rec); bs = []
            if step % 10 == 0 or step == args.steps:
                print(args.name, json.dumps(rec), flush=True)
                write_json(HERE / "status" / f"{args.name}.json", rec)
    outdir = HERE / "checkpoints" / args.name
    if outdir.exists():
        raise RuntimeError("refuse to overwrite " + str(outdir))
    outdir.mkdir(parents=True)
    model.save_pretrained(outdir); tok.save_pretrained(outdir)
    write_json(outdir / "training.json", dict(
        config=vars(args), lr=lr, steps=step, log=logs,
        wall_seconds=time.monotonic()-t0,
        schedule_sha256=sha("\n".join(str(r.get("sample_id")) for r in sched)),
        source_counts=dict(Counter(r.get("error_type", "?") for r in sched)),
        peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9))
    print("TRAIN_COMPLETE", args.name, flush=True)


if __name__ == "__main__":
    main()
