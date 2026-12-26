from common import *
from generate import generate
import subprocess
PY='/root/autodl-tmp/april/.venv/bin/python'

def main():
    if (RUN/'COLLECTED').exists():return
    tok,model=load_model();model.eval();generate(model,tok,read_jsonl(RUN/'mining_pool.jsonl'),'mining_m0')
    with (RUN/'log_mine.txt').open('a') as log:miner=subprocess.Popen([PY,'-u','mine_labels.py'],cwd=RUN,stdout=log,stderr=subprocess.STDOUT)
    with (RUN/'log_truth.txt').open('a') as log:truth=subprocess.Popen([PY,'-u','truth.py'],cwd=RUN,stdout=log,stderr=subprocess.STDOUT)
    generate(model,tok,read_jsonl(RUN/'preselected.jsonl'),'initial_m0');assert miner.wait()==0;assert truth.wait()==0;(RUN/'COLLECTED').write_text('Fixed initial predictions, source mining and model-independent truth mask complete.\n')
if __name__=='__main__':main()
