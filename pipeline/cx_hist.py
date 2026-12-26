"""Full-history retry baseline: give M0 its own failed attempt + the new error, once.

This is the strongest same-model, same-budget control: two generations, and the second
one sees MORE information than the trained student does (the student only sees the
original incorrect proof, exactly like M0's first attempt).

Only M0's 191 failures are retried; the resulting file covers all 799 so that a
cascade union can be computed directly.
"""
import gc, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig)
from peft import PeftModel
from core import (HERE, MODEL, SYSTEM, read_jsonl, write_jsonl, write_json, verify_reply)

ADAPTER = "checkpoints/control_rebuilt"
NEW = 512
BATCH = 8


def make_history(row, previous, error):
    user = (f"Compiler diagnostics:\n{row['error']}\n\nProof state:\n{row.get('state','')}\n\n"
            f"Incorrect Lean file:\n```lean\n{row['bad']}\n```\n\n"
            "Return the corrected proof body in <proof> tags.")
    feedback = ("The previous attempt did not pass Lean. Consider both the original incorrect proof "
                "and your previous attempt. Fix the proof using these diagnostics:\n" + error +
                "\nReturn only the corrected proof body in <proof> tags; keep the original theorem "
                "and imports fixed.")
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': previous}, {'role': 'user', 'content': feedback}]


def main():
    rows = {r["sample_id"]: r for r in read_jsonl(HERE / "cx_eval_view.jsonl")}
    m0 = {r["sample_id"]: r for r in read_jsonl(HERE / "cx2_m0.verified.jsonl")}
    fails = [sid for sid, r in m0.items() if not r["ok"]]
    print("M0 failures to retry:", len(fails), flush=True)
    gen_path = HERE / "m0_hist.generations.jsonl"
    done = {}
    if gen_path.exists():
        for line in gen_path.open():
            rec = json.loads(line)
            done[rec["sample_id"]] = rec
    todo = [sid for sid in fails if sid not in done]
    print("todo", len(todo), flush=True)
    if todo:
        tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        model = PeftModel.from_pretrained(base, ADAPTER)
        model.eval(); model.config.use_cache = True
        torch.manual_seed(20261212)
        t0 = time.monotonic()
        for s in range(0, len(todo), BATCH):
            chunk = todo[s:s + BATCH]
            prompts = [tok.apply_chat_template(
                make_history(rows[sid], m0[sid]["reply"], m0[sid]["error"] or "Lean rejected the proof."),
                tokenize=False, add_generation_prompt=True) for sid in chunk]
            enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, do_sample=False, max_new_tokens=NEW,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                     use_cache=True)
            replies = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            with gen_path.open("a") as f:
                for sid, rep in zip(chunk, replies):
                    rec = dict(sample_id=sid, reply=rep)
                    done[sid] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = s + len(chunk)
            print(f"hist {n}/{len(todo)} {time.monotonic()-t0:.0f}s", flush=True)
        del model, base; gc.collect(); torch.cuda.empty_cache()

    def chk(sid):
        v = verify_reply(rows[sid], done[sid]["reply"], mode="body")
        return dict(sample_id=sid, root_id=rows[sid]["root_id"], error_type=rows[sid]["error_type"],
                    reply=done[sid]["reply"], status=v["status"], ok=bool(v["ok"]),
                    error=v.get("error") or "")
    with ThreadPoolExecutor(max_workers=8) as ex:
        hist = {r["sample_id"]: r for r in ex.map(chk, fails)}
    full = []
    for sid, r in m0.items():
        full.append(hist[sid] if sid in hist else dict(r))
    write_jsonl(HERE / "m0_hist_full.verified.jsonl", full)
    write_json(HERE / "m0_hist.summary.json",
               dict(n=len(fails), passed=sum(1 for r in hist.values() if r["ok"]),
                    m0_passed=sum(1 for r in m0.values() if r["ok"]),
                    cascade=sum(1 for r in full if r["ok"])))
    print("HIST_RETRY", json.dumps(dict(retried=len(fails),
          hist_pass=sum(1 for r in hist.values() if r["ok"]),
          cascade=sum(1 for r in full if r["ok"]))), flush=True)


if __name__ == "__main__":
    main()
