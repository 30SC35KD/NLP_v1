from pathlib import Path
import sys,json,os,time,hashlib,random,math
APRIL=Path('/root/autodl-tmp/april')
R2=APRIL/'experiments/codex_repair_v1/training_round2_20261125'
sys.path.insert(0,str(R2))
from core import read_jsonl,write_jsonl,write_json,sha,prompt,prepare_pair,verify_reply,MODEL,M0,unsafe_body,canonical_prefix
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
SEED=26120421
PRIMARY=R2.parent/'repair_set_dec3_20261203'
DEADLINE=None # User explicitly superseded the old time cap: continue until SSH unavailable.

def compile_source(src,timeout=30):
    import subprocess,tempfile,signal
    from core import LEAN,lake_binary
    tmpdir=RUN/'lean_tmp';tmpdir.mkdir(exist_ok=True)
    fd,path=tempfile.mkstemp(suffix='.lean',dir=tmpdir);os.close(fd);Path(path).write_text(src,encoding='utf-8')
    env=dict(os.environ)
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):env.pop(key,None)
    start=time.monotonic();child=None
    try:
        child=subprocess.Popen([lake_binary(),'env','lean',path,'--json'],cwd=LEAN,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
        try:stdout,stderr=child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);child.communicate()
            return dict(ok=False,status='timeout',error='',diagnostics=[],seconds=time.monotonic()-start)
        diagnostics=[]
        for line in stdout.splitlines():
            try:d=json.loads(line)
            except ValueError:continue
            if isinstance(d,dict) and d.get('severity') in ('error','warning'):diagnostics.append(d)
        errors=[d for d in diagnostics if d['severity']=='error']
        ok=child.returncode==0 and not errors and not any('sorry' in str(d.get('data','')) for d in diagnostics)
        return dict(ok=ok,status='pass' if ok else 'lean_fail',error='\n\n'.join(f"line {d.get('pos',{}).get('line','?')}, column {d.get('pos',{}).get('column','?')}: {d.get('data','')}" for d in errors),diagnostics=diagnostics,seconds=time.monotonic()-start,exit_code=child.returncode,stderr=stderr[-1000:])
    finally:Path(path).unlink(missing_ok=True)

def verify_reply(row,reply):
    from core import extract_body
    body=extract_body(reply)
    if body is None:return dict(ok=False,status='format_invalid')
    if unsafe_body(body):return dict(ok=False,status='forbidden_construct')
    src=row['prefix']+'\n'+body+'\n';return {**compile_source(src,50),'candidate':src}

def load_model(adapter=None,trainable=False):
    import torch
    import fcntl
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import PeftModel,prepare_model_for_kbit_training
    if globals().get('_gpu_lock_file') is None:
        lock=(PRIMARY/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX);globals()['_gpu_lock_file']=lock
    torch.backends.cuda.matmul.allow_tf32=True
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True),
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0})
    if trainable:base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True)
    model=PeftModel.from_pretrained(base,str(adapter or M0),is_trainable=trainable)
    # Exact multi-pass DPO gradients require deterministic repeated forwards.
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.
    model.train(trainable);model.config.use_cache=not trainable
    return tok,model

def completion_item(row,body,tok,max_len=1536):
    p=prompt(row,tok);answer='<proof>\n'+body+'\n</proof>'+tok.eos_token
    pids=tok(p,add_special_tokens=False)['input_ids'];ids=tok(p+answer,add_special_tokens=False)['input_ids']
    assert ids[:len(pids)]==pids
    if len(ids)>max_len:return None
    return dict(input_ids=ids,labels=[-100]*len(pids)+ids[len(pids):])

def seq_logp(model,item):
    import torch
    import torch.nn.functional as F
    x=torch.tensor([item['input_ids']],device='cuda');y=torch.tensor(item['labels'][1:],device='cuda');mask=y!=-100
    output=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
    logits=output.logits[0,:-1,:][mask].float()
    logp=-F.cross_entropy(logits,y[mask],reduction='sum')
    return logp,int(mask.sum())

def append(path,row):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def paired(control,method):
    a={r['sample_id']:r for r in control};b={r['sample_id']:r for r in method};assert a.keys()==b.keys()
    rescued=[k for k in a if not a[k]['ok'] and b[k]['ok']];regressed=[k for k in a if a[k]['ok'] and not b[k]['ok']]
    n=len(rescued)+len(regressed)
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(len(rescued),len(regressed))+1))/(2**n)) if n else 1.
    return dict(n=len(a),control_passed=sum(r['ok'] for r in a.values()),method_passed=sum(r['ok'] for r in b.values()),rescued=len(rescued),regressed=len(regressed),p=p,rescued_ids=rescued,regressed_ids=regressed)

_native_prompt = prompt
def prompt(row,tok,feedback='real'):
    if row.get('history') is not None:
        return tok.apply_chat_template(row['history'],tokenize=False,add_generation_prompt=True)
    return _native_prompt(row,tok,feedback)
