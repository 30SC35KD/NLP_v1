from common import *
from transformers import AutoTokenizer

def main():
    if (RUN/'FROZEN').exists():return
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True);raw=read_jsonl(RUN/'candidates.jsonl');eligible=[]
    for r in raw:
        if len(tok(r['good_body'],add_special_tokens=False)['input_ids'])>384:continue
        if completion_item(r,r['good_body'],tok,2048) is None:continue
        eligible.append(r)
    assert len(eligible)>=2000,('insufficient_frozen_scale_pool',len(eligible));n=min(2200,len(eligible)-800);training=eligible[:n];test=eligible[n:n+800]
    stripped=[{k:r[k] for k in ('sample_id','root_id','error_type','prefix','bad','bad_body','error','state')} for r in training]
    assert not {r['root_id'] for r in training}&{r['root_id'] for r in test}
    write_jsonl(RUN/'mining_pool.jsonl',stripped);write_jsonl(RUN/'preselected.jsonl',test)
    epath=PRIMARY/'extra_mining_exclusion_roots.json';e=json.loads(epath.read_text());e['root_ids']=sorted(set(e['root_ids'])|{r['root_id'] for r in test});write_json(epath,e)
    write_json(RUN/'freeze_manifest.json',dict(mining_pool=n,new_confirmation=len(test),token_eligible=len(eligible),mining_sha256=sha((RUN/'mining_pool.jsonl').read_text()),test_sha256=sha((RUN/'preselected.jsonl').read_text()),protocol=json.loads((RUN/'settings.json').read_text())));(RUN/'FROZEN').write_text('All cohorts frozen before new predictions or mining.\n');print('SCALE_FROZEN',n,len(test),len(eligible),flush=True)
if __name__=='__main__':main()
