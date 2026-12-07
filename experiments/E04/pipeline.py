"""Run preparation, benchmark, then the authorized training sequentially."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def roadmap_status(text):
    path=ROOT/'ROADMAP.md';source=path.read_text()
    begin='<!-- occlusion-run-status -->';end='<!-- /occlusion-run-status -->'
    if begin not in source or end not in source:raise ValueError('Missing roadmap status anchors')
    left,rest=source.split(begin,1);_,right=rest.split(end,1)
    path.write_text(left+begin+'\n'+text+'\n'+end+right)


def run_stage(folder,script,args,phase,tracker=None):
    log=folder/'results'/f'{phase}.log'
    started=time.monotonic()
    with log.open('a') as output:
        child=subprocess.Popen([sys.executable,'-u',str(folder/script),*args],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
        save(folder/'pipeline_status.json',{'phase':phase,'pid':os.getpid(),'child_pid':child.pid,'log':str(log),'started_at_unix':time.time()})
        try:
            last=-1
            while child.poll() is None:
                if tracker and (folder/'cache/preparation_status.json').exists() and phase=='preparation':
                    status=read(folder/'cache/preparation_status.json')
                    done=status.get('clips',0)
                    if done!=last:
                        tracker.log({'preparation/clips':done,'preparation/total_clips':status.get('total',4010),
                                     'preparation/paired_images':2*status.get('processed_frames',0),
                                     'preparation/elapsed_seconds':time.monotonic()-started})
                        tracker.summary.update({'phase':phase,'prepared_clips':done})
                        last=done
                time.sleep(15)
            if child.returncode:raise RuntimeError(f'{phase} failed with exit code {child.returncode}; inspect local log')
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
    return time.monotonic()-started


def main():
    folder=HERE
    if folder.name!='occlusion_preparation':raise ValueError('Launch the pipeline from the preparation directory; resume training with train.py after numbering')
    config=read(folder/'config.json');(folder/'results').mkdir(exist_ok=True)
    if (ROOT/'experiments/E04').exists():raise ValueError('E04 already exists; inspect or resume it rather than creating a duplicate run')
    # Fail closed if an existing orchestration process is alive.
    if (folder/'pipeline_status.json').exists():
        pid=read(folder/'pipeline_status.json').get('pid')
        if pid:
            try:os.kill(pid,0)
            except ProcessLookupError:pass
            else:raise RuntimeError('A preparation pipeline is already alive')
    os.environ['WANDB_BASE_URL']=config['wandb_base_url']
    import wandb
    prep_id=uuid.uuid4().hex[:8]
    try:
        with wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],
                       id=prep_id,resume='never',group='occlusion-input-preparation',job_type='data-preparation',
                       name='Image-occlusion input preparation',dir=str(folder),config=config,
                       settings=wandb.Settings(disable_git=True,init_timeout=90)) as run:
            save(folder/'preparation_run.json',{'id':run.id,'url':run.url,'status':'preparing','pid':os.getpid()})
            run.summary.update({'phase':'preparation','training_started':False,'cloud_spend_usd':0})
            plan=wandb.Artifact('image-occlusion-preparation-plan',type='plan-and-source')
            for name in ['PLAN.md','config.json','prepare.py','occlusion.py','inputs.py','train.py','evaluate_final.py','test_occlusion.py','pipeline.py']:
                plan.add_file(str(folder/name),name=name)
            saved=run.log_artifact(plan);saved.wait(timeout=90)
            roadmap_status(f"**Preparing authorized occlusion training locally.** [W&B preparation]({run.url}). Synthetic image occlusions plus all original natural-occlusion inputs; 27-frame architecture and E02 training recipe unchanged. Training starts automatically after complete data verification and the Mac benchmark. No new training experiment number yet.")
            run_stage(folder,'prepare.py',[],'preparation',run)
            preparation=read(folder/'results/preparation.json')
            if preparation['status']!='ready' or preparation['partitions']!={'train_set':2856,'valid_set':1154}:
                raise ValueError('Preparation coverage incomplete')
            run.summary.update({'phase':'training_benchmark','prepared_clips':preparation['clips'],'preparation_seconds':preparation['seconds']})
            run_stage(folder,'train.py',['--benchmark-only','--benchmark-updates','100'],'training_benchmark')
            measured=read(folder/'results/mac_training_batch32.json')
            run.summary['training_projection_hours']=measured['projected_total_hours_with_20_percent_margin']
            if measured['projected_total_hours_with_20_percent_margin']>config['local_runtime_limit_hours']:
                raise RuntimeError('Measured training/evaluation projection exceeds the agreed 12-hour Mac limit')
            artifact=wandb.Artifact('image-occlusion-prepared-input-provenance',type='data-provenance')
            for name in ['preparation.json','mac_training_batch32.json','cache_audit.json']:
                artifact.add_file(str(folder/'results'/name),name=name)
            artifact.add_file(str(folder/'cache/contract.json'),name='contract.json')
            saved=run.log_artifact(artifact);saved.wait(timeout=90)
            preparation_link={'id':run.id,'url':run.url,'artifact':saved.qualified_name,'status':'ready','training_started':False}
            save(folder/'preparation_run.json',preparation_link)
            run.summary.update({'phase':'ready_for_training','input_artifact':saved.qualified_name,'training_started':False})
        # Number only at actual training launch. Paths in source identities are
        # relative basenames so moving the verified folder preserves the hashes.
        destination=ROOT/'experiments/E04'
        folder.rename(destination);folder=destination
        roadmap_status(f"**E04 launching: image-occlusion training.** [Executed plan](experiments/E04/PLAN.md). All 2,856 training and 1,154 validation variants verified. Fresh unchanged 27-frame model; five full epochs. [Preparation record]({preparation_link['url']}).")
        run_stage(folder,'train.py',[],'training')
        result=read(folder/'training_run.json')
        if result['status']!='completed':raise RuntimeError('Training stopped with a resumable checkpoint; inspect its status')
        metrics=read(folder/'results/training_result.json')
        roadmap_status(f"**E04 complete.** [W&B run]({result['url']}); [brief comparison](experiments/E04/runs/{result['id']}/REPORT.md). Best original-input validation coordinate RMSE: {metrics['best_validation_rmse_mm']:.2f} mm. Six paired validation conditions completed; no test use. Review clean-input and occlusion tradeoffs before the next experiment.")
        save(folder/'pipeline_status.json',{'phase':'completed','pid':os.getpid(),'training_run':result})
    except BaseException as error:
        save(folder/'pipeline_status.json',{'phase':'needs_attention','pid':os.getpid(),'error':str(error)})
        roadmap_status(f"**Occlusion workflow needs attention.** The job stopped; inspect `{folder.relative_to(ROOT)}/pipeline_status.json` and local stage logs. Completed caches and periodic checkpoints are retained. No additional experiment should start automatically.")
        raise


if __name__=='__main__':main()
