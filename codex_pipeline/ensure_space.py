from common import *
import shutil

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    root=Path('/root/april_joint_weights');archive=RUN/'optimizer_archive';archive.mkdir(exist_ok=True);moves=[]
    for run in ('fullhistory_gold_dec4_20261204','fullhistory_sft_dec4_20261204'):
        if shutil.disk_usage(root).free>=1150000000:break
        folder=root/run
        if not (folder/'sft/step64/training.json').exists():continue
        for name in ('slot1','slot0'):
            if shutil.disk_usage(root).free>=1150000000:break
            src=folder/'resume_sft'/name/'state.pt'
            if not src.exists() or src.is_symlink():continue
            assert root.resolve() in src.resolve().parents
            size=src.stat().st_size
            if shutil.disk_usage(archive).free-size<200000000:continue
            dst=archive/(run+'_'+name+'_state.pt');temp=dst.with_suffix('.partial');shutil.copyfile(src,temp);checksum=digest(src);assert digest(temp)==checksum and temp.stat().st_size==size;temp.replace(dst);link=src.with_name('state.pt.relocation_link');link.symlink_to(dst);link.replace(src);assert src.is_symlink() and digest(src)==checksum;moves.append(dict(original=str(src),relocated=str(dst),bytes=size,sha256=checksum))
    write_json(RUN/'optimizer_relocation_audit.json',dict(moves=moves,weight_free=shutil.disk_usage(root).free,data_free=shutil.disk_usage(archive).free,content_preserved=True));assert shutil.disk_usage(root).free>=1150000000,'Insufficient safe space; do not start training';print('SPACE_READY',shutil.disk_usage(root).free,flush=True)
if __name__=='__main__':main()
