"""Compare unchanged E04 and the velocity model under the same six conditions."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from reconstruction.model import Reconstructor
from occlusion import regions as event_regions
from diagnostics import Diagnostics, errors, score

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
CONTROL=ROOT/'experiments/E04'
NAMES=[f'{m}_{c}' for m in ['e04','velocity'] for c in ['original','matched_clean','occluded']]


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
    checkpoint=CONTROL/'runs/2a69d9a3/best.pt'
    if sha(checkpoint)!=config['baseline_checkpoint_sha256']:raise ValueError('E04 checkpoint changed')
    baseline=Reconstructor(**{k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    baseline.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    baseline.eval().requires_grad_(False).to('mps')
    identity={'config':config,'checkpoint_sha256':sha(out/'best.pt'),'evaluator_sha256':sha(__file__),
              'diagnostics_sha256':sha(HERE/'diagnostics.py'),'occlusion_contract_sha256':cache.occlusions.contract}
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
    old=result['overall']['e04_original']['position_mm']['coordinate_rmse']
    new=result['overall']['velocity_original']['position_mm']['coordinate_rmse']
    best=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['state']['best_validation_rmse_mm']
    if len(rows)!=1154 or frames!=293753 or abs(old-config['baseline_validation_rmse_mm'])>1e-4 or abs(new-best)>1e-4:raise ValueError('Coverage or checkpoint reproduction failed')
    if len({tuple(d['coverage'].values()) for d in result['overall'].values()})!=1:raise ValueError('Unequal output coverage')
    save(out/'comparison.json',result)
    save(out/'comparison_verification.json',{'coverage_complete':True,'baseline_difference_mm':abs(old-config['baseline_validation_rmse_mm']),
        'selected_checkpoint_difference_mm':abs(new-best),'comparison_sha256':sha(out/'comparison.json'),'test_used':False})
    lines=['# '+HERE.name+' — supervised velocity comparison','',f'All {len(rows):,} validation clips / {frames:,} frames; E04 control. No test use.','',
           '| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |','| --- | ---: | ---: | ---: |']
    import wandb
    table=wandb.Table(columns=['condition','position_RMSE_mm','velocity_RMSE_mm_s','acceleration_RMSE_mm_s2'])
    for name,m in result['overall'].items():
        values=[m[f]['coordinate_rmse'] for f in families];table.add_data(name,*values)
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
        for family,stats in m.items():
            for key,value in stats.items():
                if isinstance(value,(int,float)):run.summary[f'comparison/{name}/{family}/{key}']=value
    lines+=['','Same architecture, data exposure and five epochs; only supervised velocity MSE added. SD, P95/P99, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.',f'\n[W&B]({run.url})']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');run.log({'comparison_table':table})
    del baseline;torch.mps.empty_cache()
    return {'overall':result['overall'],'by_region':result['by_region'],'clips':len(rows),'frames':frames,
            'elapsed_seconds':result['elapsed_seconds'],'comparison_sha256':sha(out/'comparison.json')}
