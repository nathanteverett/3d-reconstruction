"""Compare E08 at 5 epochs and the new 87-frame model on the same eligible validation clips."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from protocol import load_baseline
from occlusion import regions as event_regions
from diagnostics import Diagnostics, errors, score

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
CONTROL=ROOT/'experiments/E08'
NAMES=[f'{m}_{c}' for m in ['e08','continued'] for c in ['original','matched_clean','occluded']]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


@torch.no_grad()
def predict(model,x,batch_size):
    model.eval();context=model.context
    accum=np.zeros((len(x),13,3),dtype=np.float64);count=np.zeros(len(x),dtype=np.int64)
    for offset in range(0,len(x)-context+1,batch_size):
        starts=list(range(offset,min(offset+batch_size,len(x)-context+1)))
        batch=np.stack([x[s:s+context] for s in starts])
        prediction=model(torch.from_numpy(batch).to('mps')).cpu().numpy()
        if not np.isfinite(prediction).all():raise FloatingPointError('Invalid prediction')
        for start,value in zip(starts,prediction):
            accum[start:start+context]+=value;count[start:start+context]+=1
    if np.any(count==0):raise ValueError('Uncovered source frames')
    return accum/count[:,None,None]


def final_comparison(model,cache,records,config,out,run):
    started=time.monotonic();folder=out/'comparison_cache';folder.mkdir(exist_ok=True)
    baseline=load_baseline(config)
    identity={'config':config,'checkpoint_sha256':sha(out/'best.pt'),'evaluator_sha256':sha(__file__),
              'diagnostics_sha256':sha(HERE/'diagnostics.py'),'coverage_sha256':sha(HERE/'results/coverage.json'),'occlusion_contract_sha256':cache.occlusions.contract}
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (folder/'identity.json').exists() and read(folder/'identity.json')!=identity:raise ValueError('Comparison resume changed')
    save(folder/'identity.json',identity)
    diagnostics={k:Diagnostics(config['diagnostic_thresholds']) for k in NAMES}
    regional={k:{n:[[],[],[]] for n in NAMES} for k in ['targeted','covered','uncovered','recovery']}
    actions={};rows=[];frames=0
    for index,r in enumerate(records):
        x,y,valid=cache.load(r['video'])
        matched,_=cache.occlusions.overlay(x,r['video'],0,'clean')
        changed,_=cache.occlusions.overlay(x,r['video'],0,'occluded')
        inputs=[x,matched,changed]*2
        event=cache.occlusions.load(r['video'])[2]['event']
        digest=hashlib.sha256(x.tobytes()+matched.tobytes()+changed.tobytes()+y.tobytes()+valid.tobytes()).hexdigest()
        path=folder/f'validation_{index:04d}.npz';sidecar=path.with_suffix('.json')
        if sidecar.exists():
            row=read(sidecar)
            if row['identity_hash']!=identity_hash or row['input_sha256']!=digest or row['output_sha256']!=sha(path):raise ValueError('Invalid comparison resume')
            with np.load(path,allow_pickle=False) as stored:predictions=stored['predictions']
        else:
            predictions=np.stack([predict(net,obs,config['evaluation_batch_size']) for net,obs in zip([baseline]*3+[model]*3,inputs)])
            temporary=path.with_suffix('.partial.npz');np.savez_compressed(temporary,predictions=predictions);temporary.replace(path)
            row={'clip_id':f'validation_{index:04d}','identity_hash':identity_hash,'input_sha256':digest,'output_sha256':sha(path)}
            save(sidecar,row)
        masks=event_regions(len(x),event,r['fps'],config['challenge']['recovery_seconds'])
        action=actions.setdefault(r['action'],{n:[[],[],[]] for n in NAMES})
        for name,pred,obs in zip(NAMES,predictions,inputs):
            diagnostics[name].add(pred,obs,y,valid,r['fps'])
            values=errors(pred,y,valid,r['fps'])
            for k,value in enumerate(values):action[name][k].append(value.ravel())
            for region,mask in masks.items():
                # A derivative belongs to a region if any endpoint belongs to it;
                # uncovered requires all endpoints outside the covered interval.
                vm=mask[1:]&mask[:-1] if region=='uncovered' else mask[1:]|mask[:-1]
                am=mask[2:]&mask[1:-1]&mask[:-2] if region=='uncovered' else mask[2:]|mask[1:-1]|mask[:-2]
                for k,m in enumerate([mask,vm,am]):regional[region][name][k].append(values[k][m])
        rows.append(row);frames+=len(x)
        if (index+1)%25==0 or index==0 or index+1==len(records):
            status={'phase':'final_validation_comparison','clips':index+1,'total':len(records),'elapsed_seconds':time.monotonic()-started}
            save(out/'comparison_progress.json',status);print(json.dumps(status),flush=True)
            run.log({'comparison_progress/clips':index+1})
    families=['position_mm','velocity_mm_s','acceleration_mm_s2']
    def aggregate(values):return {n:{f:score(np.concatenate(a)) for f,a in zip(families,arr)} for n,arr in values.items()}
    result={'clips':len(rows),'frames':frames,'overall':{n:d.result() for n,d in diagnostics.items()},
        'by_region':{r:aggregate(v) for r,v in regional.items()},'per_action':{r:aggregate(v) for r,v in actions.items()},
        'identity':identity,'elapsed_seconds':time.monotonic()-started,'test_used':False,
        'definitions':{'derivatives':'Unfiltered adjacent differences at native FPS; valid endpoints only; never cross clips.',
          'sd':'Population SD of Euclidean error magnitudes, not raw jitter.',
          'acceleration':'Second finite differences times FPS squared, mm/s^2; label noise may inflate this metric.',
          'subsets':'Train-derived fixed thresholds; input-jump membership can differ by input condition, but is identical for both models within a condition.',
          'limitations':'No labeled natural-visibility subset; high acceleration alone does not imply label noise; supplied release splits do not establish unseen-athlete generalization.'}}
    old=result['overall']['e08_original']['position_mm']['coordinate_rmse']
    new=result['overall']['continued_original']['position_mm']['coordinate_rmse']
    best=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['state']['best_validation_rmse_mm']
    if len(rows)!=config['expected_validation_clips'] or frames!=config['expected_validation_frames'] or abs(old-config['baseline_validation_rmse_mm'])>1e-4 or abs(new-best)>1e-4:raise ValueError('Coverage or checkpoint reproduction failed')
    if len({tuple(d['coverage'].values()) for d in result['overall'].values()})!=1:raise ValueError('Unequal output coverage')
    save(out/'comparison.json',result)
    save(out/'comparison_verification.json',{'coverage_complete':True,'baseline_difference_mm':abs(old-config['baseline_validation_rmse_mm']),
        'selected_checkpoint_difference_mm':abs(new-best),'comparison_sha256':sha(out/'comparison.json'),'test_used':False})
    lines=['# E09 — E08 five-epoch continuation with a fresh cosine cycle','',f'All {len(rows):,} validation clips / {frames:,} frames; E08 epoch-5 control; matched length-eligible coverage. No test use.','',
           '| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |','| --- | ---: | ---: | ---: |']
    import wandb
    table=wandb.Table(columns=['condition','position_RMSE_mm','velocity_RMSE_mm_s','acceleration_RMSE_mm_s2'])
    for name,m in result['overall'].items():
        values=[m[f]['coordinate_rmse'] for f in families];table.add_data(name,*values)
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
        for family,stats in m.items():
            for key,value in stats.items():
                if isinstance(value,(int,float)):run.summary[f'comparison/{name}/{family}/{key}']=value
    lines+=['','Same 87-frame context, attention layout, width, data, augmentation and losses. Continue the E08 epoch-5 weights and AdamW state for five more full epochs with a 500-update ramp from 0.00001 to 0.0001 followed by cosine decay to 0.00001. The ramp is included in the five-epoch budget. The interrupted constant-rate attempt is preserved separately and contributes no weights to this run. The parent best checkpoint remains eligible; this is not equivalent to training from scratch with a ten-epoch cosine schedule. Both models use the same 1,152 length-eligible validation clips; the two short clips are recorded in coverage.json. SD, P95/P99, predicted acceleration/jerk, jerk error, velocity-error spike events, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.',f'\n[W&B]({run.url})']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');run.log({'comparison_table':table})
    detailed=wandb.Table(columns=['condition','metric','statistic','value'])
    for name,metrics in result['overall'].items():
        for metric,stats in metrics.items():
            if isinstance(stats,dict):
                for statistic,value in stats.items():
                    if isinstance(value,(int,float)):
                        detailed.add_data(name,metric,statistic,value)
    run.log({'continuity_and_accuracy_table':detailed})
    lines += ['','## Original-input accuracy and continuity','',
        '| Metric | E08 (epoch 5) | Selected model (epochs 5–10) |','| --- | ---: | ---: |']
    for family,statistic,label in [
        ('position_mm','mean_joint_error','Mean joint position error (mm)'),
        ('position_mm','joint_error_sd','Position-error SD (mm)'),
        ('position_mm','p99','Position-error P99 (mm)'),
        ('velocity_mm_s','joint_error_sd','Velocity-error SD (mm/s)'),
        ('velocity_mm_s','p99','Velocity-error P99 (mm/s)'),
        ('acceleration_mm_s2','p99','Acceleration-error P99 (mm/s²)'),
        ('jerk_error_mm_s3','p99','Jerk-error P99 (mm/s³)'),
        ('predicted_acceleration_magnitude_mm_s2','p99','Predicted acceleration P99 (mm/s²; not error)'),
        ('predicted_jerk_magnitude_mm_s3','p99','Predicted jerk P99 (mm/s³; not error)'),
        ('velocity_error_spikes','events_per_joint_minute','Velocity-error spike events per joint minute'),
        ('velocity_error_spikes','p95_duration_s','Spike duration P95 (s)'),
        ('velocity_error_spikes','fraction_valid_time_above_threshold','Fraction of valid time above spike threshold'),
        ('fast_speed_bias_mm_s','mean','Fast-motion signed speed bias (mm/s)'),
        ('fast_peak_diagnostic','mean_absolute_offset_s','Local peak absolute timing difference (s)'),
        ('fast_peak_diagnostic','median_local_peak_speed_ratio','Local peak speed ratio')]:
        a=result['overall']['e08_original'][family][statistic]
        b=result['overall']['continued_original'][family][statistic]
        lines.append(f'| {label} | {a:.6g} | {b:.6g} |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    del baseline;torch.mps.empty_cache()
    return {'overall':result['overall'],'by_region':result['by_region'],'clips':len(rows),'frames':frames,
            'elapsed_seconds':result['elapsed_seconds'],'comparison_sha256':sha(out/'comparison.json')}
