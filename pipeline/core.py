"""Shared, immutable-context Lean repair protocol and strict verifier."""
from __future__ import annotations
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT=Path(os.environ.get('APRIL_ROOT','/root/autodl-tmp/april'))
HERE=Path(__file__).resolve().parent
MODEL=Path(os.environ.get('MODEL_7B',str(ROOT/'ms_cache/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master')))
M0=Path(os.environ.get('M0_ADAPTER',str(ROOT/'checkpoints/m0_7b')))
LEAN=Path(os.environ.get('LEAN_ENV',str(ROOT/'lean_env')))
SYSTEM='''Repair the Lean 4 proof using the compiler diagnostics. The imports, surrounding context and theorem statement are fixed. Return only the replacement proof body after := by, enclosed in <proof> and </proof>. Preserve indentation. Do not repeat the imports or theorem statement. Never use sorry, admit, new axioms or new declarations.'''

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')

def write_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(p)

def sha(text): return hashlib.sha256(text.encode()).hexdigest()

def strip_comments(src):
    # Keep offsets while removing nested Lean comments and quoted strings.
    out=list(src); i=0; depth=0; string=False
    while i<len(src):
        pair=src[i:i+2]
        if depth:
            if pair=='/-': out[i:i+2]='  '; depth+=1; i+=2; continue
            if pair=='-/': out[i:i+2]='  '; depth-=1; i+=2; continue
            if src[i]!='\n': out[i]=' '
            i+=1; continue
        if string:
            if src[i]=='\\' and i+1<len(src): out[i:i+2]='  '; i+=2; continue
            if src[i]=='"': string=False
            if src[i]!='\n': out[i]=' '
            i+=1; continue
        if pair=='/-': out[i:i+2]='  '; depth=1; i+=2; continue
        if pair=='--':
            while i<len(src) and src[i]!='\n': out[i]=' '; i+=1
            continue
        if src[i]=='"': out[i]=' '; string=True
        i+=1
    return ''.join(out)

DECL=re.compile(r'(?m)^\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([\w\'.]+)\b')
def split_proof(src):
    clean=strip_comments(src)
    matches=list(DECL.finditer(clean))
    if len(matches)!=1: raise ValueError('requires one named theorem')
    decl=matches[0]
    marker=re.search(r':=\s*by\b',clean[decl.end():])
    if marker is None: raise ValueError('requires a tactic proof')
    end=decl.end()+marker.end()
    return src[:end],src[end:].strip('\n'),decl.group(1),end

def canonical_prefix(src): return ' '.join(strip_comments(src).split())

def prepare_pair(row):
    r=dict(row)
    if not re.search(r'(?m)^import\s',r['bad']): raise ValueError('not self-contained')
    pb,bb,name,offset=split_proof(r['bad'])
    pg,bg,_,_=split_proof(r['good'])
    if canonical_prefix(pb)!=canonical_prefix(pg): raise ValueError('context or theorem changed in gold')
    if unsafe_body(bg): raise ValueError('unsupported gold body')
    r.update(prefix=pb, bad_body=bb, good_body=bg, theorem_name=name, body_offset=offset)
    return r

def unsafe_body(body):
    clean=strip_comments(body)
    if re.search(r'\b(sorry|admit|sorryAx|axiom|constant)\b',clean): return True
    return bool(re.search(r'(?m)^\s*(?:theorem|lemma|example|def|opaque|instance|macro|syntax|elab|run_cmd|namespace|section|import)\b',clean))

def changed_intervals(bad,good,offset):
    a=bad.splitlines(keepends=True); b=good.splitlines(keepends=True)
    starts=[0]
    for line in a: starts.append(starts[-1]+len(line))
    spans=[]
    for tag,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if tag=='equal': continue
        if i==j:
            i=min(i,max(0,len(a)-1)); j=min(i+1,len(a))
        begin=max(offset,starts[i]); end=starts[j]
        if end>begin: spans.append((begin,end))
    return spans

def prompt(row,tok,feedback='real'):
    err=row['error'] if feedback=='real' else ('' if feedback=='none' else feedback)
    state=row.get('state','') if feedback=='real' else ''
    user=f"Compiler diagnostics:\n{err}\n\nProof state:\n{state}\n\nIncorrect Lean file:\n```lean\n{row['bad']}\n```\n\nReturn the corrected proof body in <proof> tags."
    return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)

def training_item(row,tok,max_len=1536):
    p=prompt(row,tok)
    answer='<proof>\n'+row['good_body']+'\n</proof>'+tok.eos_token
    enc=tok(p+answer,add_special_tokens=False,return_offsets_mapping=True)
    ids=enc['input_ids']; offsets=enc['offset_mapping']
    if len(ids)>max_len: return None
    plen=len(tok(p,add_special_tokens=False)['input_ids'])
    # Chat delimiters ensure the prefix tokenization does not merge with answer.
    if ids[:plen]!=tok(p,add_special_tokens=False)['input_ids']: raise ValueError('unstable prompt token boundary')
    labels=[-100]*plen+ids[plen:]
    bad_at=p.rfind(row['bad'])
    if bad_at<0: raise ValueError('proof not found in prompt')
    spans=changed_intervals(row['bad'],row['good'],row['body_offset'])
    loc=[]
    for a,b in offsets:
        ra,rb=a-bad_at,b-bad_at
        if a==b or ra<row['body_offset'] or rb>len(row['bad']): loc.append(-100)
        else: loc.append(int(any(ra<y and rb>x for x,y in spans)))
    return dict(input_ids=ids,labels=labels,loc_labels=loc,
                sample_id=row['sample_id'],source=row['source'],root_id=row['root_id'])

def extract_body(reply):
    m=re.search(r'<proof>(.*?)</proof>',reply,re.S)
    if not m: return None
    body=m.group(1).strip('\n')
    return body if body.strip() else None

def extract_full(reply):
    # Accept the first complete Lean block; trailing prose is not Lean code.
    # Tolerate duplicated opening fences observed in the original M0 outputs.
    inside=False;block=[]
    for line in reply.splitlines():
        if re.fullmatch(r'\s*```(?:lean|Lean)?\s*',line):
            if inside and block and DECL.search(strip_comments('\n'.join(block))):
                return '\n'.join(block).strip()
            inside=True;block=[]
        elif inside:block.append(line)
    keep=[l for l in reply.splitlines() if not re.fullmatch(r'\s*```(?:lean|Lean)?\s*',l)]
    src='\n'.join(keep).strip()
    return src if DECL.search(strip_comments(src)) else None

def lake_binary():
    toolchain=(LEAN/'lean-toolchain').read_text().strip().replace('/','--').replace(':','---')
    p=Path('/root/.elan/toolchains')/toolchain/'bin/lake'
    if p.exists(): return str(p)
    matches=list(Path('/root/.elan/toolchains').glob('*/bin/lake'))
    if matches: return str(matches[0])
    raise RuntimeError('pinned Lake not found')

def compile_source(src,timeout=50):
    tmpdir=HERE/'lean_tmp';tmpdir.mkdir(exist_ok=True)
    fd,path=tempfile.mkstemp(suffix='.lean',dir=tmpdir)
    os.close(fd);Path(path).write_text(src,encoding='utf-8')
    env=dict(os.environ)
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'): env.pop(key,None)
    start=time.monotonic()
    try:
        p=subprocess.run([lake_binary(),'env','lean',path,'--json'],cwd=LEAN,env=env,capture_output=True,text=True,timeout=timeout)
        diagnostics=[]
        for line in p.stdout.splitlines():
            try:
                obj=json.loads(line)
                if isinstance(obj,dict) and obj.get('severity') in ('error','warning'): diagnostics.append(obj)
            except ValueError: pass
        errors=[d for d in diagnostics if d.get('severity')=='error']
        sorry_warning=any('sorry' in str(d.get('data','')) for d in diagnostics)
        return dict(ok=p.returncode==0 and not sorry_warning,status='pass' if p.returncode==0 and not sorry_warning else 'lean_fail',
                    error='\n\n'.join(f"line {d.get('pos',{}).get('line','?')}, column {d.get('pos',{}).get('column','?')}: {d.get('data','')}" for d in errors),
                    diagnostics=diagnostics,seconds=time.monotonic()-start,
                    stderr=p.stderr[-1000:],exit_code=p.returncode)
    except subprocess.TimeoutExpired:
        return dict(ok=False,status='timeout',error='',diagnostics=[],seconds=time.monotonic()-start)
    finally: Path(path).unlink(missing_ok=True)

def verify_reply(row,reply,mode='body'):
    if mode=='body':
        body=extract_body(reply)
        if body is None: return dict(ok=False,status='format_invalid')
        src=row['prefix']+'\n'+body+'\n'
    else:
        src=extract_full(reply)
        if src is None: return dict(ok=False,status='format_invalid')
        try: prefix,body,_,_=split_proof(src)
        except ValueError: return dict(ok=False,status='task_changed')
        if canonical_prefix(prefix)!=canonical_prefix(row['prefix']): return dict(ok=False,status='task_changed')
    if unsafe_body(body): return dict(ok=False,status='forbidden_construct')
    result=compile_source(src)
    result['candidate']=src
    return result

OLD_PROMPT='''You repair Lean 4 proofs. Output ONLY one ```lean code block containing
the complete corrected file. Preserve the imports and the theorem statement
exactly. No commentary, no explanations, no comments in the code.

Incorrect file:
```lean
{bad}
```

Compiler error:
{err}

Proof state:
{state}

Corrected file:
'''
