from common import *
from cache import logps
import argparse,torch
import torch.nn.functional as F
WEIGHTS=Path('/root/april_joint_weights')/RUN.name
def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm',choices=['sft','preserve_dpo','dual_dpo']);arm=ap.parse_args().arm;cfg=json.loads((RUN/'settings.json').read_text());dest=WEIGHTS/arm;dest.mkdir(parents=True,exist_ok=True)
    if (dest/f"step{cfg['steps']}"/'training.json').exists():return
    failures=read_jsonl(RUN/'train.jsonl');replay=read_jsonl(RUN/'replay.jsonl');refs={r['sample_id']:r['scores'] for r in read_jsonl(RUN/'reference_scores.jsonl')};rng=random.Random(cfg['seed']);schedule=[];fpool=[];rpool=[];visits={}
    for i in range(cfg['steps']*cfg['accum']):
        if i%4==3:
            if not rpool:rpool=list(replay);rng.shuffle(rpool)
            schedule.append((rpool.pop(),'replay','positive'))
        else:
            if not fpool:fpool=list(failures);rng.shuffle(fpool)
            r=fpool.pop();v=visits.get(r['root_id'],0);visits[r['root_id']]=v+1;negative='original' if (v+int(sha('credit-side:'+r['root_id'])[:8],16))%2==0 else 'model';schedule.append((r,'failure',negative))
    hs=sha(json.dumps([(r['sample_id'],view,n) for r,view,n in schedule]));write_json(RUN/f'schedule_{arm}.json',dict(hash=hs,presentations=len(schedule),failure=sum(v=='failure' for r,v,n in schedule),replay=sum(v=='replay' for r,v,n in schedule),original_negative=sum(v=='failure' and n=='original' for r,v,n in schedule),unique_roots=len({r['root_id'] for r,v,n in schedule})))
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);random.seed(cfg['seed']);scratch=WEIGHTS/('resume_'+arm);pointer=dest/'resume_pointer.json';restoring=pointer.exists();saved=scratch/json.loads(pointer.read_text())['slot'] if restoring else None
    tok,model=load_model(saved or M0,trainable=True);params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01);first=0;logs=[];previous=0
    if restoring:
        st=torch.load(saved/'state.pt',map_location='cpu',weights_only=False);assert st['schedule_hash']==hs;opt.load_state_dict(st['optimizer']);first=st['step']*cfg['accum'];logs=st['logs'];previous=st['wall_seconds'];torch.set_rng_state(st['rng']);torch.cuda.set_rng_state(st['cuda_rng'])
    start=time.monotonic();pending=[];initial_checked=False
    for micro,(r,view,negative) in enumerate(schedule):
        if micro<first:continue
        if view=='replay' or arm=='sft':
            values=logps(model,r['item'] if view=='replay' else r['items']['positive']);loss=-values.mean();assert torch.isfinite(loss);(loss/cfg['accum']).backward();record=dict(loss=float(loss.detach()),positive_nll=float(loss.detach()),preference=0.,gap=0.);del values,loss
        else:
            negative='model' if arm=='preserve_dpo' else negative
            with torch.no_grad():pc0=logps(model,r['items']['positive']).sum()
            values=logps(model,r['items'][negative]);rn=values.sum();gap=(pc0-refs[r['sample_id']]['positive'])-(rn.detach()-refs[r['sample_id']][negative]);coefficient=(cfg['beta']*torch.sigmoid(-cfg['beta']*gap)).detach();preference=-F.logsigmoid(cfg['beta']*gap)
            assert torch.isfinite(preference);(coefficient*rn/cfg['accum']).backward();del values,rn
            pc=logps(model,r['items']['positive']);sc=pc.sum();nll=-pc.mean();drift=float((sc.detach()-pc0).abs());assert drift<.1,('repeated_forward_drift',drift)
            ((-coefficient*sc+cfg['nll_anchor']*nll)/cfg['accum']).backward();record=dict(loss=float(preference+cfg['nll_anchor']*nll.detach()),positive_nll=float(nll.detach()),preference=float(preference),gap=float(gap))
            if not initial_checked and not restoring:
                assert abs(float(gap))<.5,('initial_reference_mismatch',float(gap));write_json(RUN/f'initial_reference_{arm}.json',dict(gap=float(gap),repeated_forward_drift=drift,status='PASSED'));initial_checked=True
            del pc,sc,nll,pc0,gap,coefficient,preference
        pending.append(record)
        if (micro+1)%cfg['accum']:continue
        step=(micro+1)//cfg['accum'];lr=cfg['lr']*min(1.,step/6)*.5*(1+math.cos(math.pi*max(0,step-6)/(cfg['steps']-6)))
        for g in opt.param_groups:g['lr']=lr
        norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);opt.step();opt.zero_grad(set_to_none=True);rec={k:sum(x[k] for x in pending)/len(pending) for k in pending[0]};pending=[];rec.update(step=step,gradient_norm=float(norm),lr=lr,wall_seconds=previous+time.monotonic()-start);logs.append(rec)
        if step%4==0:write_json(RUN/f'train_status_{arm}.json',rec);print('NATIVE_TRAIN',arm,json.dumps(rec),flush=True)
        if step%32==0:
            slot='../sft/step64' if step==64 else 'slot32';d=scratch/slot;d.mkdir(parents=True,exist_ok=True);model.save_pretrained(d);temp=d/'state.pt.tmp';torch.save(dict(step=step,optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),logs=logs,wall_seconds=rec['wall_seconds'],schedule_hash=hs),temp);temp.replace(d/'state.pt');write_json(pointer,dict(slot=slot,step=step))
        if step==cfg['steps']:
            d=dest/f'step{step}';d.mkdir(parents=True,exist_ok=True);model.save_pretrained(d);write_json(d/'training.json',dict(arm=arm,step=step,settings=cfg,schedule_hash=hs,logs=logs,initial_adapter=str(M0),train_sha256=sha((RUN/'train.jsonl').read_text()),replay_sha256=sha((RUN/'replay.jsonl').read_text())));print('NATIVE_CHECKPOINT',arm,step,flush=True)
if __name__=='__main__':main()
