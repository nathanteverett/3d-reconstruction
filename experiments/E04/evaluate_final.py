"""Paired full-validation challenge on original and augmented-training models."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from occlusion import regions as event_regions

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
BASE=ROOT/'experiments/E02'
sys.path.insert(0,str(ROOT/'src'))
from reconstruction.model import Reconstructor
NAMES=['baseline_original','baseline_matched_clean','baseline_occluded','augmented_original','augmented_matched_clean','augmented_occluded']


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def predict(model,x,batch_size):
    model.eval();context=model.context
    accum=np.zeros((len(x),13,3),dtype=np.float64);count=np.zeros(len(x),dtype=np.int64)
    for offset in range(0,len(x)-context+1,batch_size):
        starts=list(range(offset,min(offset+batch_size,len(x)-context+1)))
        batch=np.stack([x[s:s+context] for s in starts])
        pred=model(torch.from_numpy(batch).to('mps')).cpu().numpy()
        if not np.isfinite(pred).all():raise FloatingPointError('Invalid prediction')
        for start,value in zip(starts,pred):
            accum[start:start+context]+=value;count[start:start+context]+=1
    if np.any(count==0):raise ValueError('Uncovered source frames')
    return accum/count[:,None,None]


def score(errors):
    values=np.asarray(errors,dtype=np.float64);values=values[np.isfinite(values)]
    if not len(values):return {'observations':0,'coordinate_rmse':None,'mean_joint_error':None,'joint_error_sd':None,'p95':None,'p99':None}
    return {'observations':int(len(values)),'coordinate_rmse':float(np.sqrt(np.mean(values**2)/3)),
        'mean_joint_error':float(values.mean()),'joint_error_sd':float(values.std()),
        'p95':float(np.percentile(values,95)),'p99':float(np.percentile(values,99))}


def metrics(p,v):
    return {name:{'position_mm':score(p[i]),'velocity_mm_s':score(v[i])} for i,name in enumerate(NAMES)}


def publish_report(result,out,run):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,family,unit in zip(axes,['position_mm','velocity_mm_s'],['mm','mm/s']):
        for shift,prefix,color,label in [(-.18,'baseline','#496272','E02 baseline'),(.18,'augmented','#147f79','Occlusion training')]:
            values=[result['overall'][prefix+'_'+condition][family]['coordinate_rmse'] for condition in ['original','matched_clean','occluded']]
            bars=ax.bar(np.arange(3)+shift,values,.36,color=color,label=label)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
        ax.set_xticks([0,1,2],labels=['Original','Matched clean','Image occluded'])
        ax.set_ylabel('Coordinate RMSE ('+unit+')')
        ax.set_title('Position' if family=='position_mm' else 'Velocity')
        ax.set_ylim(0,ax.get_ylim()[1]*1.15);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9)
    fig.suptitle(HERE.name+' · full validation · identical reference labels',fontsize=15,weight='bold')
    fig.savefig(out/'comparison.png',dpi=145);plt.close(fig)
    lines=['# '+HERE.name+' — Image-occlusion training','',
        f"All {result['clips']:,} validation clips / {result['frames']:,} frames. No test use.",'',
        '| Model / input | Position RMSE (mm) | Velocity RMSE (mm/s) |','| --- | ---: | ---: |']
    for name in NAMES:
        m=result['overall'][name]
        lines.append(f"| {name.replace('_',' ')} | {m['position_mm']['coordinate_rmse']:.2f} | {m['velocity_mm_s']['coordinate_rmse']:.2f} |")
    lines += ['', 'Both models see identical inputs in each condition. The synthetic challenge covers one projected body joint for 0.1–0.3 seconds per clip, then uses actual frozen-estimator outputs and scores. Matched clean reruns isolate backend differences. Original validation includes existing natural occlusions, but has no verified visibility labels for a separate natural-occlusion score.', '',
        'Checkpoint selection used original-input validation RMSE only. Region, movement, joint, recovery and error-tail breakdowns are in comparison.json. Changes in overall metrics may dilute a short intervention; inspect covered and recovery regions too.', '',
        'The architecture, 27-frame context, five-epoch recipe and position loss are unchanged. Review clean-input tradeoffs and personal-video behavior before choosing another experiment.', '', f'[W&B run]({run.url})']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import wandb
    table=wandb.Table(columns=['condition','position_rmse_mm','velocity_rmse_mm_s','position_error_sd_mm','velocity_error_sd_mm_s'])
    for name,m in result['overall'].items():
        p=m['position_mm'];v=m['velocity_mm_s']
        table.add_data(name,p['coordinate_rmse'],v['coordinate_rmse'],p['joint_error_sd'],v['joint_error_sd'])
        for family,values in m.items():
            for key,value in values.items():run.summary['comparison/'+name+'/'+family+'/'+key]=value
    for region,conditions in result['by_region'].items():
        for name,m in conditions.items():
            for family,values in m.items():
                for key,value in values.items():run.summary['regions/'+region+'/'+name+'/'+family+'/'+key]=value
    run.log({'comparison_table':table,'comparison_plot':wandb.Image(str(out/'comparison.png'))})


def final_comparison(model,cache,records,config,out,run):
    began=time.monotonic();folder=out/'comparison_cache';folder.mkdir(exist_ok=True)
    old=torch.load(BASE/'runs/ba9b8d61/best.pt',map_location='cpu',weights_only=False)
    if sha(BASE/'runs/ba9b8d61/best.pt')!=config['baseline_checkpoint_sha256']:raise ValueError('Baseline changed')
    baseline=Reconstructor(**{k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    baseline.load_state_dict(old['model']);baseline.eval().requires_grad_(False).to('mps')
    identity={'config':config,'checkpoint_sha256':sha(out/'best.pt'),'evaluator_sha256':sha(__file__),
              'inputs_sha256':sha(HERE/'inputs.py'), 'occlusion_contract_sha256':cache.occlusions.contract}
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (folder/'identity.json').exists() and read(folder/'identity.json')!=identity:raise ValueError('Comparison resume changed')
    save(folder/'identity.json',identity)
    rows=[];p_chunks=[];v_chunks=[];masks={k:[] for k in ['targeted','covered','uncovered','recovery']};vmasks={k:[] for k in masks}
    actions=[];vactions=[];groups=[];vgroups=[]
    for index,r in enumerate(records):
        x,y,valid=cache.load(r['video'])
        matched,_=cache.occlusions.overlay(x,r['video'],0,'clean')
        changed,_=cache.occlusions.overlay(x,r['video'],0,'occluded')
        event=cache.occlusions.load(r['video'])[2]['event']
        input_digest=hashlib.sha256(x.tobytes()+matched.tobytes()+changed.tobytes()+y.tobytes()+valid.tobytes()).hexdigest()
        output=folder/f'validation_{index:04d}.npz';sidecar=output.with_suffix('.json')
        if sidecar.exists():
            row=read(sidecar)
            if row['identity_hash']!=identity_hash or row['input_sha256']!=input_digest or row['output_sha256']!=sha(output):
                raise ValueError('Invalid comparison resume')
            with np.load(output) as saved:p=saved['position_error_mm'];v=saved['velocity_error_mm_s']
        else:
            positions=[];velocities=[];pairs=valid[1:] & valid[:-1]
            for network,observations in [(baseline,x),(baseline,matched),(baseline,changed),(model,x),(model,matched),(model,changed)]:
                pred=predict(network,observations,config['evaluation_batch_size'])
                pe=np.linalg.norm(pred-y,axis=-1)*1000
                ve=np.linalg.norm(np.diff(pred,axis=0)-np.diff(y,axis=0),axis=-1)*r['fps']*1000
                positions.append(np.where(valid,pe,np.nan));velocities.append(np.where(pairs,ve,np.nan))
            p=np.stack(positions);v=np.stack(velocities)
            temporary=output.with_suffix('.partial.npz');np.savez_compressed(temporary,position_error_mm=p,velocity_error_mm_s=v);temporary.replace(output)
            row={'clip_id':f'validation_{index:04d}','frames':len(x),'event':event,'identity_hash':identity_hash,
                 'input_sha256':input_digest,'output_sha256':sha(output),'metrics':metrics(p,v)}
            save(sidecar,row)
        rows.append(row);p_chunks.append(p);v_chunks.append(v)
        regions=event_regions(len(x),event,r['fps'],config['challenge']['recovery_seconds'])
        for key,mask in regions.items():
            masks[key].append(mask)
            vmasks[key].append(~(regions['covered'][1:]|regions['covered'][:-1]) if key=='uncovered' else (mask[1:]|mask[:-1]))
        group=hashlib.sha256(r['group'].encode()).hexdigest()[:12]
        actions.extend([r['action']]*len(x));vactions.extend([r['action']]*(len(x)-1));groups.extend([group]*len(x));vgroups.extend([group]*(len(x)-1))
        if (index+1)%25==0 or index==0 or index+1==len(records):
            progress={'phase':'final_validation_comparison','clips':index+1,'total':len(records),'elapsed_seconds':time.monotonic()-began}
            save(out/'comparison_progress.json',progress);print(json.dumps(progress),flush=True)
            run.log({'comparison_progress/clips':index+1})
    del baseline;torch.mps.empty_cache()
    p=np.concatenate(p_chunks,axis=1);v=np.concatenate(v_chunks,axis=1);del p_chunks,v_chunks
    if not np.array_equal(np.isfinite(p),np.broadcast_to(np.isfinite(p[0]),p.shape)) or not np.array_equal(np.isfinite(v),np.broadcast_to(np.isfinite(v[0]),v.shape)):
        raise ValueError('Conditions have different label coverage')
    action=np.asarray(actions);va=np.asarray(vactions);group=np.asarray(groups);vg=np.asarray(vgroups)
    result={'clips':len(rows),'frames':sum(row['frames'] for row in rows),'overall':metrics(p,v),
        'challenge_events_created':len(rows),
        'by_region':{key:metrics(p[:,np.concatenate(masks[key])],v[:,np.concatenate(vmasks[key])]) for key in masks},
        'per_action':{a:metrics(p[:,action==a],v[:,va==a]) for a in sorted(set(action))},
        'per_joint':{str(j):metrics(p[:,:,j],v[:,:,j]) for j in range(13)},
        'per_recording_group':{g:metrics(p[:,group==g],v[:,vg==g]) for g in sorted(set(group))},
        'identity':identity,'elapsed_seconds':time.monotonic()-began,
        'definitions':{'rmse':'sqrt(mean(squared Euclidean joint error)/3)','sd':'Population SD of Euclidean error magnitudes, not actual motion variability.',
        'velocity_regions':'Targeted/covered/recovery pairs touch at least one region endpoint; uncovered pairs touch neither covered endpoint. Regions can overlap.',
        'limitations':'Correlated frames/views and supplied-split provenance limits; Synthetic patches are not natural visibility labels. Original inputs contain natural occlusions but no separately annotated natural-occlusion subgroup.'}}
    expected=config['baseline_validation_rmse_mm'];actual=result['overall']['baseline_original']['position_mm']['coordinate_rmse']
    best_rmse=read(out/'history.json')[torch.load(out/'best.pt',map_location='cpu',weights_only=False)['state']['best_epoch']-1]['validation']['coordinate_rmse_mm']
    new_rmse=result['overall']['augmented_original']['position_mm']['coordinate_rmse']
    if len(rows)!=1154 or result['frames']!=293753 or abs(actual-expected)>1e-4 or abs(new_rmse-best_rmse)>1e-4:
        raise ValueError('Coverage or checkpoint reproduction failed')
    save(out/'comparison.json',result)
    save(out/'comparison_verification.json',{'coverage_complete':True,'baseline_difference_mm':abs(actual-expected),
        'selected_checkpoint_difference_mm':abs(new_rmse-best_rmse),'comparison_sha256':sha(out/'comparison.json'),
        'paired_inputs':True,'test_used':False,'resumed_clips_verified':True})
    publish_report(result,out,run)
    return {'overall':result['overall'],'by_region':result['by_region'],'clips':len(rows),'frames':result['frames'],
        'elapsed_seconds':result['elapsed_seconds'],'comparison_sha256':sha(out/'comparison.json')}
