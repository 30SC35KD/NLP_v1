from common import *
import torch,torch.nn.functional as F
def logps(model,item):
    x=torch.tensor([item['input_ids']],device='cuda');y=torch.tensor(item['labels'][1:],device='cuda');mask=y!=-100;out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
    return -F.cross_entropy(out.logits[0,:-1][mask].float(),y[mask],reduction='none')
def main():
    path=RUN/'reference_scores.jsonl';rows=read_jsonl(RUN/'train.jsonl');done={r['sample_id'] for r in read_jsonl(path)} if path.exists() else set();tok,model=load_model();model.eval()
    with torch.inference_mode():
        for r in rows:
            if r['sample_id'] in done:continue
            scores={key:float(logps(model,it).sum()) for key,it in r['items'].items()};append(path,dict(sample_id=r['sample_id'],scores=scores))
    print('REFERENCE_CACHE_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
