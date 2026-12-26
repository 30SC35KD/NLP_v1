from common import *
from core import extract_body
from history import make_history
from generate import generate

def main():
    if (RUN/'results.json').exists():return
    rows=read_jsonl(RUN/'confirmation.jsonl');valid={r['sample_id'] for r in rows};initial=[v for v in read_jsonl(RUN/'initial_m0.verified.jsonl') if v['sample_id'] in valid];assert len(initial)==len(rows);first={v['sample_id']:v for v in initial};fail=[r for r in rows if not first[r['sample_id']]['ok']];hist=[];feedback=[]
    for r in fail:
        v=first[r['sample_id']];hist.append({**r,'history':make_history(r,v['reply'],v.get('error') or v['status'])});body=extract_body(v['reply'])
        if body and v.get('candidate') and v['status']=='lean_fail':feedback.append({**r,'bad':v['candidate'],'bad_body':body,'error':v['error'],'state':''})
        else:feedback.append({**r,'error':r['error']+'\nPrevious repair was invalid ('+v['status']+'). Return valid <proof> tags. Previous answer:\n'+v['reply'][:1500]})
    tok,model=load_model();model.eval();base=generate(model,tok,hist,'base.fullhistory');fb=generate(model,tok,feedback,'base.feedback')
    model.load_adapter('/root/april_joint_weights/native_failure_credit_dec4_20261204/sft/step64',adapter_name='small');model.set_adapter('small');model.eval();small=generate(model,tok,fail,'small.original')
    large=None
    if not (RUN/'SKIP_TRAINING.json').exists():
        model.load_adapter(str(Path('/root/april_joint_weights')/RUN.name/'sft/step64'),adapter_name='large');model.set_adapter('large');model.eval();large=generate(model,tok,fail,'large.original')
    model.load_adapter('/root/april_joint_weights/native_tme_confirm_dec4_20261204/sft/step64',adapter_name='reference');model.set_adapter('reference');model.eval();reference=generate(model,tok,fail,'reference.original')
    variants=dict(base_fullhistory=base,base_feedback=fb,small_original=small,reference_original=reference)
    if large is not None:variants['large_original']=large
    counts={k:sum(v['ok'] for v in initial)+sum(v['ok'] for v in vs) for k,vs in variants.items()};cfg=json.loads((RUN/'settings.json').read_text());alpha=cfg['confirm_alpha'];positive=lambda x:x['method_passed']>x['control_passed'] and x['p']<alpha
    smallp=paired(base,small);smallq=paired(fb,small);p=paired(base,large) if large is not None else None;q=paired(fb,large) if large is not None else None;scale=paired(small,large) if large is not None else None;target=paired(reference,small)
    training=json.loads((RUN/'training_manifest.json').read_text()) if (RUN/'training_manifest.json').exists() else None
    result=dict(n=len(rows),raw_n=800,initial_m0=sum(v['ok'] for v in initial),initial_failures=len(fail),cascade_passed=counts,additional_passed={k:sum(v['ok'] for v in vs) for k,vs in variants.items()},primary_vs_fullhistory_m0=p,primary_vs_feedback=q,fixed_small_vs_fullhistory_m0=smallp,fixed_small_vs_feedback=smallq,descriptive_scale_comparison=scale,descriptive_same58_selfC_vs_referenceG=target,predeclared_primary_positive=bool(large is not None and positive(p) and positive(q)),fixed_small_confirmation_positive=positive(smallp) and positive(smallq),confirm_alpha=alpha,significant_scale_benefit=bool(scale and scale['method_passed']>scale['control_passed'] and scale['p']<.05),modelcalls_per_eligible_question=1+len(fail)/len(rows),training=training,protocol=cfg)
    write_json(RUN/'results.json',result);print('SCALE_FIXED_RESULTS',json.dumps(result),flush=True)
if __name__=='__main__':main()
