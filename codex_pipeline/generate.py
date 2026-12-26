from common import *
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import torch

def generate(model,tok,rows,stem):
    if (RUN/(stem+'.summary.json')).exists():return read_jsonl(RUN/(stem+'.verified.jsonl'))
    path=RUN/(stem+'.generations.jsonl');saved=read_jsonl(path) if path.exists() else [];done={g['sample_id']:g for g in saved};jobs={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(rows),16):
            group=rows[start:start+16];texts=[prompt(r,tok) for r in group];lengths=[len(x) for x in tok(texts,add_special_tokens=False)['input_ids']];size=max(1,min(16,24576//max(lengths)))
            for offset in range(0,len(group),size):
                batch=group[offset:offset+size];ss=texts[offset:offset+size]
                if any(r['sample_id'] not in done for r in batch):
                    x=tok(ss,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
                    with torch.inference_mode():out=model.generate(**x,do_sample=False,max_new_tokens=512,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
                    replies=tok.batch_decode(out[:,x['input_ids'].shape[1]:],skip_special_tokens=True)
                    for r,text,reply in zip(batch,ss,replies,strict=True):
                        sid=r['sample_id']
                        if sid in done:assert done[sid]['reply']==reply;continue
                        g={k:r[k] for k in ('sample_id','root_id','error_type')};g.update(reply=reply,input_hash=sha(text));append(path,g);done[sid]=g
                for r,text in zip(batch,ss,strict=True):
                    g=done[r['sample_id']];assert g['input_hash']==sha(text);jobs[r['sample_id']]=pool.submit(verify_reply,r,g['reply'])
            print('FULLHISTORY_EVAL',stem,min(start+16,len(rows)),len(rows),flush=True)
        vs=[{**done[r['sample_id']],**jobs[r['sample_id']].result()} for r in rows]
    write_jsonl(RUN/(stem+'.verified.jsonl'),vs);summary=dict(n=len(rows),passed=sum(v['ok'] for v in vs),status=dict(Counter(v['status'] for v in vs)));write_json(RUN/(stem+'.summary.json'),summary);print('FULLHISTORY_SCORE',stem,json.dumps(summary),flush=True);return vs
