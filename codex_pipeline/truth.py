from common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import fcntl

def main():
    lock=(RUN/'truth.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if (RUN/'TRUTH_COMPLETE').exists():return
    rows=read_jsonl(RUN/'preselected.jsonl');path=RUN/'truth_outcomes.jsonl';saved=read_jsonl(path) if path.exists() else [];done={r['sample_id']:r for r in saved}
    write_json(RUN/'truth_status.json',dict(status='running',pid=os.getpid(),n=len(rows),done=len(done),time=time.time()))
    def check(r):
        g=compile_source(r['prefix']+'\n'+r['good_body']+'\n',35)
        b=compile_source(r['bad'],35) if g['ok'] else None
        return dict(sample_id=r['sample_id'],root_id=r['root_id'],ok=bool(g['ok'] and b and b['status']=='lean_fail'),reference=g['status'],input=b['status'] if b else 'not_checked')
    with ThreadPoolExecutor(max_workers=4) as ex:
        jobs=[ex.submit(check,r) for r in rows if r['sample_id'] not in done]
        for future in as_completed(jobs):
            v=future.result();append(path,v);done[v['sample_id']]=v
            if len(done)%32==0:write_json(RUN/'truth_status.json',dict(status='running',pid=os.getpid(),n=len(rows),done=len(done),time=time.time()));print('FINAL_TRUTH',len(done),len(rows),flush=True)
    assert len(done)==len(rows);kept=[r for r in rows if done[r['sample_id']]['ok']];cfg=json.loads((RUN/'settings.json').read_text());assert len(kept)>=cfg['minimum_valid']
    write_jsonl(RUN/'confirmation.jsonl',kept);write_json(RUN/'confirmation_manifest.json',dict(n=len(kept),raw_n=len(rows),confirmation_sha256=sha((RUN/'confirmation.jsonl').read_text()),preselected_sha256=sha((RUN/'preselected.jsonl').read_text()),eligibility_model_independent=True,drops=dict(Counter(v['reference']+'/'+v['input'] for v in done.values() if not v['ok'])),protocol=cfg))
    write_json(RUN/'truth_status.json',dict(status='complete',n=len(rows),kept=len(kept),time=time.time()));(RUN/'TRUTH_COMPLETE').write_text('Fixedmodelindependenteligibilitymask.\n')
if __name__=='__main__':
    try:main()
    except Exception as e:write_json(RUN/'truth_status.json',dict(status='error',error=repr(e),time=time.time()));raise
