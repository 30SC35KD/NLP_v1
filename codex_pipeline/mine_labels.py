from common import *
from core import extract_body
from concurrent.futures import ThreadPoolExecutor,as_completed
import re,difflib
TOKEN=r"\s+|[\w']+(?:\.[\w']+)*|[^\w\s]"

def mine(r,v):
    bbody=extract_body(v['reply']);out=dict(sample_id=r['sample_id'],root_id=r['root_id'],found=False,status='ineligible')
    if v['status']!='lean_fail' or not bbody or unsafe_body(bbody):return out
    a=re.findall(TOKEN,r['bad_body']);b=re.findall(TOKEN,bbody);ops=[op for op in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op[0]!='equal'];k=len(ops);out['k']=k
    if not 2<=k<=4:return out
    original=compile_source(r['prefix']+'\n'+r['bad_body']+'\n',18)
    if original['status']!='lean_fail':return {**out,'status':'original_'+original['status']}
    trials=[]
    for mask in sorted(range(1,(1<<k)-1),key=lambda m:(m.bit_count(),m)):
        body=[];end=0
        for i,(_,lo,hi,newlo,newhi) in enumerate(ops):body+=a[end:lo];body+=b[newlo:newhi] if mask&(1<<i) else a[lo:hi];end=hi
        child=''.join(body+a[end:])
        if unsafe_body(child):continue
        verdict=compile_source(r['prefix']+'\n'+child+'\n',18);trials.append(dict(mask=mask,status=verdict['status']))
        if verdict['ok']:
            target=dict(sample_id=r['sample_id'],root_id=r['root_id'],error_type=r['error_type'],row=r,positive_body=child,negative_original=r['bad_body'],negative_model=bbody,error_b=v.get('error') or v['status'],k=k,mask=mask,reference_used=False)
            return {**out,'found':True,'status':'pass','target':target,'trials':trials}
    return {**out,'status':'no_verified_subset','trials':trials}

def main():
    rows=read_jsonl(RUN/'mining_pool.jsonl');verdicts={v['sample_id']:v for v in read_jsonl(RUN/'mining_m0.verified.jsonl')};path=RUN/'mining_outcomes.jsonl';done={v['sample_id']:v for v in read_jsonl(path)} if path.exists() else {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        jobs=[ex.submit(mine,r,verdicts[r['sample_id']]) for r in rows if r['sample_id'] not in done]
        for job in as_completed(jobs):
            v=job.result();append(path,v);done[v['sample_id']]=v
            if len(done)%32==0:write_json(RUN/'mining_status.json',dict(done=len(done),total=len(rows),new_labels=sum(x['found'] for x in done.values()),time=time.time()));print('SCALE_MINE',len(done),sum(x['found'] for x in done.values()),flush=True)
    labels=[v['target'] for v in done.values() if v['found']];labels.sort(key=lambda r:sha('scale-target:'+r['root_id']));write_jsonl(RUN/'new_labels.jsonl',labels);write_json(RUN/'mining_results.json',dict(source_roots=len(rows),m0_failed=sum(not v['ok'] for v in verdicts.values()),new_labels=len(labels),references_used_for_child_construction=False));print('SCALE_MINE_DONE',len(labels),flush=True)
if __name__=='__main__':main()
