"""Resumable complete validation of the four frozen E03 input conditions."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
E03=HERE.parent
ROOT=HERE.parents[2]
BASE=ROOT/'experiments/E02'
CACHE=E03/'cache/full_validation'
RESULTS=HERE/'results'
sys.path.insert(0,str(E03))
from evaluate import read,save,sha,predict,Reconstructor,ClipCache,read_manifest
from filters import four_conditions,CONDITIONS
import numpy as np
import torch

JOINTS=['head','left_shoulder','right_shoulder','left_elbow','right_elbow',
        'left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']


def atomic_save(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    save(temporary,data);os.replace(temporary,path)


def score(errors):
    """Euclidean error magnitudes to coordinate RMSE and descriptive tail metrics."""
    x=np.asarray(errors,dtype=np.float64)
    x=x[np.isfinite(x)]
    if not len(x):raise ValueError('Empty metric population')
    median=float(np.median(x))
    return {'joint_observations':int(len(x)), 'coordinate_rmse':float(np.sqrt(np.mean(x*x)/3)),
        'mean_joint_error':float(x.mean()), 'joint_error_sd':float(x.std()),
        'median_joint_error':median,'mad_unscaled':float(np.median(abs(x-median))),
        'iqr':float(np.percentile(x,75)-np.percentile(x,25)),
        'p95_joint_error':float(np.percentile(x,95)), 'p99_joint_error':float(np.percentile(x,99)),
        'max_joint_error':float(x.max())}


def summary(p,v):
    return {name:{'position_mm':score(p[i]),'velocity_mm_s':score(v[i])} for i,name in enumerate(CONDITIONS)}


def paired_tail(errors):
    data=np.asarray(errors).reshape(4,-1)
    mask=np.isfinite(data[0])
    if not np.array_equal(np.isfinite(data),np.broadcast_to(mask,data.shape)):
        raise ValueError('Treatment validity masks differ')
    data=data[:,mask];n=max(1,int(np.ceil(data.shape[1]*.01)))
    indices=np.argsort(data[0],kind='stable')[-n:]
    threshold=float(np.percentile(data[0],99))
    return {name:{'baseline_worst_one_percent_count':n,
        'mean_error_on_baseline_tail':float(data[i,indices].mean()),
        'mean_change_on_baseline_tail':float((data[i,indices]-data[0,indices]).mean()),
        'fraction_improved_on_baseline_tail':float(np.mean(data[i,indices]<data[0,indices])),
        'baseline_p99_threshold':threshold,'fraction_above_baseline_p99':float(np.mean(data[i]>threshold))}
        for i,name in enumerate(CONDITIONS)}


def aggregate(records,rows):
    p_chunks=[];v_chunks=[];p_action=[];v_action=[];p_group=[];v_group=[]
    for r,row in zip(records,rows):
        with np.load(CACHE/'clips'/f"{row['clip_id']}.npz") as data:
            p_chunks.append(data['position_error_mm'].copy());v_chunks.append(data['velocity_error_mm_s'].copy())
        p_action.extend([r['action']]*row['frames']);v_action.extend([r['action']]*(row['frames']-1))
        p_group.extend([row['group_id']]*row['frames']);v_group.extend([row['group_id']]*(row['frames']-1))
    p=np.concatenate(p_chunks,axis=1);v=np.concatenate(v_chunks,axis=1)
    del p_chunks,v_chunks
    pa=np.asarray(p_action);va=np.asarray(v_action);pg=np.asarray(p_group);vg=np.asarray(v_group)
    actions={a:summary(p[:,pa==a],v[:,va==a]) for a in sorted(set(pa))}
    joints={joint:summary(p[:,:,j],v[:,:,j]) for j,joint in enumerate(JOINTS)}
    groups={g:summary(p[:,pg==g],v[:,vg==g]) for g in sorted(set(pg))}
    comparisons={}
    for name in CONDITIONS:
        comparisons[name]={}
        for metric in ('position_mm','velocity_mm_s'):
            for unit,values in [('clips',[row['conditions'] for row in rows]),('groups',list(groups.values()))]:
                differences=np.array([item[name][metric]['coordinate_rmse']-item['control'][metric]['coordinate_rmse'] for item in values])
                comparisons[name][f'{metric}_{unit}']={'count':len(values),'improved':int(np.sum(differences < -1e-9)),
                    'worsened':int(np.sum(differences > 1e-9)),'unchanged':int(np.sum(abs(differences)<=1e-9)),
                    'median_rmse_change':float(np.median(differences)),'mean_rmse_change':float(differences.mean())}
    result={'scope':'Complete supplied validation set; inference only with unchanged E03 settings. No test evaluation or tuning.',
        'clips':len(rows),'frames':sum(row['frames'] for row in rows),'recording_groups':len(groups),
        'conditions':summary(p,v),'per_action':actions,'per_joint':joints,'per_recording_group':groups,
        'paired_comparisons':comparisons,'paired_position_tail_mm':paired_tail(p),'paired_velocity_tail_mm_s':paired_tail(v),
        'gate':{'rejected_joint_frames':sum(row['rejected_joint_frames'] for row in rows),
                'forced_resets':sum(row['forced_resets'] for row in rows),
                'input_joint_frames':int(p.shape[1]*p.shape[2])},
        'definitions':{'coordinate_rmse':'sqrt(mean(Euclidean joint error squared)/3), matching E02 coordinate RMSE.',
            'joint_error_sd':'Population SD (ddof=0) of Euclidean error magnitudes, not predicted motion variability.',
            'velocity':'Adjacent-frame differences / native dt, valid endpoints only, no cross-clip pairs.',
            'limitations':'Correlated frames/cameras; no independent-sample confidence claim. Supplied group/source identity limitations remain.'}}
    result['gate']['rejected_fraction']=result['gate']['rejected_joint_frames']/result['gate']['input_joint_frames']
    # Compact empirical quantiles permit chart reproduction without sharing coordinates/errors.
    quantiles=np.r_[np.linspace(0,95,96),np.linspace(95.1,99.9,49),99.99,100]
    result['plot_quantiles']={'percentiles':quantiles.tolist(),
        'position_mm':{name:np.nanpercentile(p[i],quantiles).tolist() for i,name in enumerate(CONDITIONS)},
        'velocity_mm_s':{name:np.nanpercentile(v[i],quantiles).tolist() for i,name in enumerate(CONDITIONS)}}
    return result


def main():
    RESULTS.mkdir(parents=True,exist_ok=True);(CACHE/'clips').mkdir(parents=True,exist_ok=True)
    config=read(HERE/'config.json');pilot=read(E03/'results/input_provenance.json')
    if sha(E03/'config.json')!=pilot['config_sha256']:raise ValueError('Pilot settings changed')
    for name in ('filters.py','evaluate.py'):
        if sha(E03/name)!=pilot['source_sha256'][name]:raise ValueError('Pilot implementation changed')
    if config['filter']!=read(E03/'config.json')['filter']:raise ValueError('Full-validation settings differ')
    checkpoint_path=BASE/'runs/ba9b8d61/best.pt'
    if sha(checkpoint_path)!=config['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    for name,digest in checkpoint['provenance']['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen E02 source changed')
    if sha(BASE/'cache/clip_manifest.json')!=checkpoint['config']['split_manifest_sha256']:raise ValueError('Split changed')
    records=read_manifest(BASE/'cache/clip_manifest.json','valid_set')
    if len(records)!=1154 or sum(r['expected_frames_from_metadata'] for r in records)!=293753:raise ValueError('Validation coverage changed')
    cache=ClipCache(BASE/'cache/full_local',records,context=27)
    private_manifest=[{'clip_id':f'validation_{i:04d}','record':r,
                       'group_id':'group_'+hashlib.sha256(r['group'].encode()).hexdigest()[:12]} for i,r in enumerate(records)]
    save(CACHE/'manifest.json',private_manifest)
    provenance={'checkpoint_sha256':sha(checkpoint_path),'pilot_config_sha256':sha(E03/'config.json'),
        'full_config_sha256':sha(HERE/'config.json'),'manifest_sha256':sha(CACHE/'manifest.json'),
        'full_split_sha256':sha(BASE/'cache/clip_manifest.json'),
        'source_sha256':{'run.py':sha(__file__),'filters.py':sha(E03/'filters.py'),'evaluate.py':sha(E03/'evaluate.py')},
        'plan_sha256':sha(HERE/'PLAN.md'),'torch_version':str(torch.__version__)}
    provenance_hash=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    if (RESULTS/'provenance.json').exists() and read(RESULTS/'provenance.json')!=provenance:raise ValueError('Resume provenance changed')
    save(RESULTS/'provenance.json',provenance)
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU unavailable')
    torch.set_num_threads(4)
    model=Reconstructor(**{k:checkpoint['config'][k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    model.load_state_dict(checkpoint['model']);model.eval().requires_grad_(False).to('mps')
    benchmark_record=records[0];bx,_,_=cache.load(benchmark_record['video'])
    predict(model,bx[:min(len(bx),59)])
    start=time.perf_counter();arms,_=four_conditions(bx,np.arange(len(bx))/benchmark_record['fps'],config['filter'])
    for name in CONDITIONS:predict(model,arms[name],config['batch_size'])
    torch.mps.synchronize();elapsed=time.perf_counter()-start
    benchmark={'clip_frames':len(bx),'all_four_conditions_seconds':elapsed,
        'projected_minutes_by_windows':elapsed*sum(r['expected_frames_from_metadata']-26 for r in records)/(len(bx)-26)/60,
        'scope':'Warm cached input filtering plus frozen inference; no extraction/rendering.'}
    save(RESULTS/'benchmark.json',benchmark);print(json.dumps({'phase':'benchmark',**benchmark}),flush=True)
    os.environ['WANDB_BASE_URL']=config['wandb_base_url']
    import wandb
    previous=read(RESULTS/'run.json') if (RESULTS/'run.json').exists() else None
    run=wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],group='E03',
        name='E03 — full validation — fixed filters',job_type='full-validation',config=config,dir=str(HERE),
        **({'id':previous['run_id'],'resume':'must'} if previous else {}))
    metadata={'run_id':run.id,'url':run.url,'status':'running'};save(RESULTS/'run.json',metadata)
    artifact=wandb.Artifact('e03-full-validation-inputs',type='evaluation-plan-source-provenance')
    for path,label in [(HERE/'PLAN.md','PLAN.md'),(HERE/'config.json','config.json'),(Path(__file__),'run.py'),
        (E03/'filters.py','frozen_filters.py'),(E03/'evaluate.py','frozen_pilot_inference.py'),
        (RESULTS/'provenance.json','provenance.json'),(RESULTS/'benchmark.json','benchmark.json')]:artifact.add_file(str(path),name=label)
    logged=run.log_artifact(artifact);logged.wait(timeout=90)
    run.use_artifact('nathanteverett/3d-reconstruction/e03-filter-pilot-inputs:v0')
    run.use_artifact('nathanteverett/3d-reconstruction/e10-full-data-run-1-results:v0')
    metadata['input_artifact']=logged.qualified_name;save(RESULTS/'run.json',metadata)
    pilot_cases={c['record']['video']:c['case_id'] for c in read(E03/'cache/selection.json')}
    rows=[];start=time.perf_counter();processed_windows=0;new_windows=0;pilot_verified=[]
    total_windows=sum(r['expected_frames_from_metadata']-26 for r in records)
    try:
        for i,(record,entry) in enumerate(zip(records,private_manifest)):
            clip_id=entry['clip_id'];npz=CACHE/'clips'/f'{clip_id}.npz';sidecar=npz.with_suffix('.json')
            x,y,valid=cache.load(record['video'])
            input_sha=sha(BASE/'cache/full_local/clips'/Path(record['video']).with_suffix('.npz'))
            if sidecar.exists():
                row=read(sidecar)
                if row['provenance_hash']!=provenance_hash or row['input_sha256']!=input_sha or sha(npz)!=row['output_sha256']:
                    raise ValueError('Invalid resume checkpoint')
            else:
                began=time.perf_counter();t=np.arange(len(x))/record['fps'];pairs=valid[1:]&valid[:-1];dt=np.diff(t)[:,None,None]
                arms,diag=four_conditions(x,t,config['filter']);positions=[];velocities=[];max_diff={}
                old=np.load(E03/'cache'/f"{pilot_cases[record['video']]}.npz") if record['video'] in pilot_cases else None
                try:
                    for name in CONDITIONS:
                        pred=predict(model,arms[name],config['batch_size'])
                        if old is not None:
                            np.testing.assert_array_equal(arms[name],old['input_'+name])
                            max_diff[name]=float(np.max(abs(pred-old['prediction_'+name])))
                            if max_diff[name]>1e-7:raise ValueError('Pilot prediction mismatch')
                        error=np.linalg.norm(pred-y,axis=-1)*1000
                        verr=np.linalg.norm(np.diff(pred,axis=0)/dt-np.diff(y,axis=0)/dt,axis=-1)*1000
                        positions.append(np.where(valid,error,np.nan));velocities.append(np.where(pairs,verr,np.nan))
                finally:
                    if old is not None:old.close()
                p=np.stack(positions);v=np.stack(velocities)
                temporary=npz.with_suffix('.tmp.npz');np.savez_compressed(temporary,position_error_mm=p,velocity_error_mm_s=v)
                os.replace(temporary,npz)
                row={'clip_id':clip_id,'group_id':entry['group_id'],'action':record['action'],'frames':len(x),'fps':record['fps'],
                    'conditions':summary(p,v),'rejected_joint_frames':int(diag['rejected'].sum()),'forced_resets':int(diag['forced_reset'].sum()),
                    'seconds':time.perf_counter()-began,'input_sha256':input_sha,'output_sha256':sha(npz),
                    'provenance_hash':provenance_hash,'pilot_max_difference_m':max_diff}
                atomic_save(sidecar,row);new_windows+=len(x)-26
            rows.append(row);processed_windows+=len(x)-26
            if row['pilot_max_difference_m']:pilot_verified.append(row['clip_id'])
            wall=time.perf_counter()-start
            remaining=(total_windows-processed_windows)*wall/new_windows if new_windows else None
            progress={'phase':'evaluating','completed_clips':len(rows),'total_clips':len(records),
                'completed_frames':sum(r['frames'] for r in rows),'elapsed_seconds_this_process':wall,
                'estimated_remaining_seconds':remaining,'run_id':run.id}
            atomic_save(CACHE/'status.json',progress)
            if (i+1)%10==0 or i==0 or i+1==len(records):
                print(json.dumps(progress),flush=True)
                log={'progress/clips':len(rows),'progress/fraction':len(rows)/len(records),'progress/remaining_minutes':remaining/60 if remaining else 0}
                for name in CONDITIONS:
                    for metric in ('position_mm','velocity_mm_s'):
                        values=[r['conditions'][name][metric] for r in rows]
                        log[f'running/{name}/{metric}_rmse']=float(np.sqrt(sum(a['coordinate_rmse']**2*a['joint_observations'] for a in values)/sum(a['joint_observations'] for a in values)))
                run.log(log)
        atomic_save(CACHE/'status.json',{'phase':'aggregating','completed_clips':len(rows),'run_id':run.id})
        save(RESULTS/'per_clip.json',rows)
        result=aggregate(records,rows)
        expected=read(BASE/'results/full_data_run_1.json')['best_validation_rmse_mm']
        baseline_error=abs(result['conditions']['control']['position_mm']['coordinate_rmse']-expected)
        if baseline_error>.0001:raise ValueError('Full-validation baseline does not reproduce E02')
        if len(pilot_verified)!=6:raise ValueError('Not all overlapping pilot clips were verified')
        for name,digest in [('filters.py',pilot['source_sha256']['filters.py']),('evaluate.py',pilot['source_sha256']['evaluate.py'])]:
            if sha(E03/name)!=digest:raise ValueError('Executed inference code changed')
        if sha(checkpoint_path)!=config['checkpoint_sha256']:raise ValueError('Frozen weights changed')
        result.update(run_id=run.id,url=run.url,elapsed_seconds_this_process=time.perf_counter()-start,
                      config=config,input_artifact=logged.qualified_name,provenance=provenance)
        save(RESULTS/'evaluation.json',result)
        verification={'coverage_complete':True,'clips':len(rows),'frames':result['frames'],'recording_groups':result['recording_groups'],
            'baseline_expected_rmse_mm':expected,'baseline_absolute_difference_mm':baseline_error,
            'pilot_clips_verified':pilot_verified,'checkpoint_unchanged':True,'filter_and_inference_code_unchanged':True,
            'no_training':True,'no_test_evaluation':True,'no_tuning':True,'result_sha256':sha(RESULTS/'evaluation.json')}
        save(RESULTS/'verification.json',verification)
        for name,metrics in result['conditions'].items():
            for family,values in metrics.items():
                for k,value in values.items():run.summary[f'full_validation/{name}/{family}/{k}']=value
        artifact=wandb.Artifact('e03-full-validation-results',type='full-validation-results')
        for name in ['evaluation.json','verification.json','per_clip.json']:artifact.add_file(str(RESULTS/name),name=name)
        output=run.log_artifact(artifact);output.wait(timeout=90)
        metadata.update(status='evaluation_complete_report_pending',results_artifact=output.qualified_name)
        save(RESULTS/'run.json',metadata)
        run.summary.update({'status':metadata['status'],'results_artifact':output.qualified_name,'training':False,'test_used':False})
        run.finish();atomic_save(CACHE/'status.json',{'phase':'evaluation_complete','clips':len(rows),'run_id':metadata['run_id']})
    except BaseException as error:
        atomic_save(CACHE/'status.json',{'phase':'error','completed_clips':len(rows),'error':str(error),'run_id':run.id})
        run.finish(exit_code=1);raise


if __name__=='__main__':main()
