from common import *
import subprocess,fcntl
PY='/root/autodl-tmp/april/.venv/bin/python'

def main():
    lock=(RUN/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUN/'results.json').exists():return
    if not (RUN/'FROZEN').exists():
        with (RUN/'log_freeze.txt').open('a') as log:subprocess.run([PY,'-u','freeze.py'],cwd=RUN,stdout=log,stderr=subprocess.STDOUT,check=True)
    main=RUN.parent/'fullhistory_sft_dec4_20261204';gold=RUN.parent/'fullhistory_gold_dec4_20261204'
    write_json(RUN/'status.json',dict(status='waiting_prior_fixed_comparisons',pid=os.getpid(),time=time.time()))
    while not (main/'fresh_results.json').exists():time.sleep(10)
    while True:
        f=gold/'status.json';s=json.loads(f.read_text()) if f.exists() else {}
        if s.get('status') in ('complete','skipped_primary_not_robust'):break
        if s.get('status')=='error':raise RuntimeError('Gold control failed, check before GPU reuse')
        time.sleep(10)
    for script in ('collect.py','prepare_training.py','ensure_space.py','train.py','evaluate.py'):
        if (RUN/'SKIP_TRAINING.json').exists():write_json(RUN/'status.json',dict(status='complete_insufficient_labels',time=time.time()));return
        write_json(RUN/'status.json',dict(status='running',current=script,pid=os.getpid(),time=time.time()))
        with (RUN/('log_'+script+'.txt')).open('a') as log:subprocess.run([PY,'-u',script]+(['sft'] if script=='train.py' else []),cwd=RUN,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(RUN/'status.json',dict(status='complete',time=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as e:write_json(RUN/'status.json',dict(status='error',error=repr(e),time=time.time()));raise
