from common import *
from history import make_history
from transformers import AutoTokenizer

def main():
    if (RUN/'PREPARED').exists():return
    cfg=json.loads((RUN/'settings.json').read_text());new=read_jsonl(RUN/'new_labels.jsonl');tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True);old=read_jsonl(RUN.parent/'native_failure_credit_dec4_20261204/train.jsonl');eligible=[]
    for r in new:
        row=r['row'];item=completion_item(row,r['positive_body'],tok,2048)
        if item is not None:eligible.append({**r,'row':row,'items':{'positive':item}})
    chosen=eligible[:cfg['scale_max_new']]
    if len(chosen)<cfg['scale_min_new']:write_json(RUN/'SKIP_TRAINING.json',dict(reason='Insufficient verified new labels for meaningful scale test',available=len(chosen),required=cfg['scale_min_new']));return
    train=old+chosen;replay=read_jsonl(RUN.parent/'fullhistory_sft_dec4_20261204/replay.jsonl');testroots={r['root_id'] for r in read_jsonl(RUN/'preselected.jsonl')};assert not testroots&{r['root_id'] for r in train+replay}
    write_jsonl(RUN/'train.jsonl',train);write_jsonl(RUN/'replay.jsonl',replay);write_jsonl(RUN/'reference_scores.jsonl',[]);write_json(RUN/'training_manifest.json',dict(train_roots=len(train),old_roots=len(old),new_roots=len(chosen),eligible_new=len(eligible),replay=64,steps=64,max_actual_input=max(len(r['items']['positive']['input_ids']) for r in train),new_targets_use_no_reference_proof=True));(RUN/'PREPARED').write_text('Fixed larger dataset, same64update budget as small58control.\n')
if __name__=='__main__':main()
