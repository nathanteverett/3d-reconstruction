"""Verify already uploaded results and close W&B cleanly; never train/evaluate."""
import base64
import hashlib
import json
import os
from pathlib import Path
import datetime

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments/E06'
OUT=EXP/'runs/6feeb7e6'
os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
import wandb

def read(p):return json.loads(p.read_text())
def save(p,v):
    q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)

result=read(OUT/'results.json');comparison=read(OUT/'comparison_verification.json')
assert result['status']=='completed' and len(result['history'])==5
assert result['history'][-1]['update']==98355 and result['best_epoch']==4
assert comparison['coverage_complete'] and comparison['selected_checkpoint_difference_mm']==0
assert hashlib.sha256((OUT/'comparison.json').read_bytes()).hexdigest()==comparison['comparison_sha256']
api=wandb.Api(timeout=45);remote=api.run('nathanteverett/3d-reconstruction/6feeb7e6')
artifact=api.artifact('nathanteverett/3d-reconstruction/e06-acceleration-results:v0')
assert str(artifact.state)=='COMMITTED'
expected={'best.pt','results.json','comparison.json','REPORT.md','comparison_verification.json',*[f'epoch_{i}.pt' for i in range(1,6)]}
assert set(artifact.manifest.entries)==expected
verified={}
for name,entry in artifact.manifest.entries.items():
    p=OUT/name
    digest=base64.b64encode(hashlib.md5(p.read_bytes()).digest()).decode()
    assert digest==entry.digest, name
    verified[name]={'md5_base64':digest,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
before={'local_run':read(EXP/'training_run.json'),'status':read(OUT/'status.json'),'remote_state':remote.state,'remote_summary_status':remote.summary.get('status')}
backup=OUT/'completion_recovery_before.json'
if not backup.exists():save(backup,before)
verification={'computation_completed':True,'all_five_epochs':True,'total_updates':98355,'all_six_validation_conditions':True,
 'results_artifact':artifact.qualified_name,'artifact_state':str(artifact.state),'verified_files':verified,
 'original_issue':'Final artifact wait timed out after results upload; all ten uploaded files now match local files.',
 'training_or_evaluation_repeated':False,'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
save(OUT/'completion_verification.json',verification)
with wandb.init(entity='nathanteverett',project='3d-reconstruction',id='6feeb7e6',resume='must',dir=str(EXP),
 settings=wandb.Settings(disable_git=True,init_timeout=60)) as run:
    run.summary.update({'status':'completed','results_artifact':artifact.qualified_name,'completed_epochs':5,
      'best_epoch':4,'best_validation_rmse_mm':result['best_validation_rmse_mm'],'test_used':False,'cloud_spend_usd':0,
      'completion_recovery':'Verified committed artifact digests after final upload wait timeout; no repeated training/evaluation.',
      'completion_verified_files':len(verified),'original_final_upload_wait_timed_out':True})
    report=wandb.Artifact('e06-completion-verification',type='completion-audit')
    report.add_file(str(OUT/'completion_verification.json'),name='completion_verification.json')
    report.add_file(__file__,name='reconcile.py')
    run.log_artifact(report)
launch=before['local_run'];launch.update(status='completed',results_artifact=artifact.qualified_name,updates=98355,
 completion_note='Recovered bookkeeping after final upload timeout; results verified, no retraining.')
launch['original_completion_error']=launch.pop('error',None)
save(EXP/'training_run.json',launch);save(OUT/'run.json',launch)
status=before['status'];status.update(phase='completed',completion_verified=True)
save(OUT/'status.json',status)
remote=wandb.Api(timeout=45).run('nathanteverett/3d-reconstruction/6feeb7e6')
verification.update(remote_state=remote.state,remote_summary_status=remote.summary.get('status'))
save(OUT/'completion_verification.json',verification)
print(json.dumps({'status':launch['status'],'remote_state':remote.state,'remote_summary_status':remote.summary.get('status'),'verified_result_files':len(verified),'artifact':artifact.qualified_name,'training_repeated':False}),flush=True)
