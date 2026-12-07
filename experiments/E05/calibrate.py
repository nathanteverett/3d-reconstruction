"""Training-only reference audit and a fixed, conservative gradient-scale coefficient."""
import json
import hashlib
import numpy as np
import torch
from train import HERE, BASE, CONTROL, read, save, sha, new_model, make_batch
from data import ClipCache, EpochWindows, read_manifest
from inputs import OcclusionCache
from reconstruction.model import position_mse
from losses import velocity_mse
from diagnostics import fields


def summary(a):
    x=np.asarray(a);x=x[np.isfinite(x)]
    return {'n':len(x),'mean':float(x.mean()),'sd':float(x.std()),
            'p50':float(np.percentile(x,50)),'p95':float(np.percentile(x,95)),
            'p99':float(np.percentile(x,99)),'max':float(x.max())}


def gradient_probe(model,batch):
    x,y,valid,fps=(torch.from_numpy(a).to('mps') for a in batch)
    prediction=model(x);p=position_mse(prediction,y,valid);v,_=velocity_mse(prediction,y,valid,fps)
    params=list(model.parameters())
    gp=torch.autograd.grad(p,params,retain_graph=True);gv=torch.autograd.grad(v,params)
    pn=torch.sqrt(sum(g.square().sum() for g in gp));vn=torch.sqrt(sum(g.square().sum() for g in gv))
    cosine=sum((a*b).sum() for a,b in zip(gp,gv))/(pn*vn)
    result={'position_mse_m2':float(p.detach()),'velocity_mse_m2_s2':float(v.detach()),
            'position_gradient_norm':float(pn),'velocity_gradient_norm':float(vn),
            'gradient_cosine':float(cosine)}
    if not all(np.isfinite(v) for v in result.values()) or result['velocity_gradient_norm']<=0:raise ValueError('Nonfinite calibration')
    return result


def main():
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
    torch.set_num_threads(4)
    cfg=read(HERE/'config.json');records=read_manifest(BASE/'cache/clip_manifest.json','train_set')
    cache=ClipCache(BASE/'cache/full_local',records,cfg['context'],capacity=len(records))
    cache.occlusions=OcclusionCache(CONTROL/'cache',records,BASE/'cache/full_local')
    speeds=[];accelerations=[];input_speeds=[];reversals=[];events=[];rates={}
    for r in records:
        x,y,valid=cache.load(r['video']);f=fields(x,y,valid,r['fps'])
        s=f['reference_speed'];a=f['reference_acceleration'];inp=f['input_speed']
        speeds.append(s[f['pairs']]);accelerations.append(a[f['triples']]);input_speeds.append(inp.ravel())
        cos=np.sum(f['velocity'][1:]*f['velocity'][:-1],axis=-1)/np.maximum(s[1:]*s[:-1],1e-12)
        reversals.append((cos[f['triples']]<-.5))
        flat=int(np.nanargmax(a));frame,joint=np.unravel_index(flat,a.shape)
        events.append({'clip_sha256':hashlib.sha256(r['video'].encode()).hexdigest(),'action':r['action'],
            'middle_frame':int(frame+1),'joint':int(joint),'fps':r['fps'],'reference_acceleration_m_s2':float(a[frame,joint])})
        rates.setdefault(str(r['fps']),[]).append(s[f['pairs']])
    speed=np.concatenate(speeds);acc=np.concatenate(accelerations);inp=np.concatenate(input_speeds)
    thresholds={'reference_speed_p95':float(np.percentile(speed,95)),
                'reference_acceleration_p99':float(np.percentile(acc,99)),
                'input_speed_p99':float(np.percentile(inp,99))}
    audit={'partition':'train_set','clips':len(records),'reference_speed_m_s':summary(speed),
        'reference_speed_tail_energy':{str(bound):{'pairs':int((speed>bound).sum()),
            'fraction':float((speed>bound).mean()),'squared_speed_fraction':float(np.sum(speed[speed>bound]**2)/np.sum(speed**2))} for bound in [10,20,100]},
        'reference_acceleration_m_s2':summary(acc),'input_speed_normalized_xy_s':summary(inp),
        'reference_speed_by_native_fps':{k:summary(np.concatenate(v)) for k,v in rates.items()},
        'adjacent_reference_velocity_reversal_fraction_cosine_below_minus_half':float(np.concatenate(reversals).mean()),
        'largest_reference_acceleration_candidates':sorted(events,key=lambda r:-r['reference_acceleration_m_s2'])[:12],
        'thresholds':thresholds,'definitions':'Thresholds pool unique training frames/pairs; original 2D inputs; unfiltered native-time differences. Reversals include slow motion. Candidates are flags for visual review, NOT verified label noise. No targets removed, smoothed or downweighted.',
        'split_manifest_sha256':sha(BASE/'cache/clip_manifest.json'),'file_index_sha256':sha(BASE/'cache/full_local/file_index.json')}
    save(HERE/'results/reference_audit.json',audit)
    windows=EpochWindows(records,cfg['context'],cfg['seed'])
    indices=np.random.default_rng(cfg['calibration_seed']).choice(len(windows),cfg['calibration_batches']*cfg['batch_size'],replace=False)
    model=new_model(cfg);checkpoint=CONTROL/'runs/2a69d9a3/best.pt'
    if sha(checkpoint)!=cfg['baseline_checkpoint_sha256']:raise ValueError('Baseline changed')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model']);model.eval()
    rows=[]
    for offset in range(0,len(indices),cfg['batch_size']):
        row=gradient_probe(model,make_batch(cache,windows,indices[offset:offset+cfg['batch_size']],0,cfg)[0])
        rows.append(row);print(json.dumps({'calibration_batch':len(rows),**row}),flush=True)
    coefficient=float(cfg['calibration_target_gradient_ratio']*np.median([r['position_gradient_norm']/r['velocity_gradient_norm'] for r in rows]))
    # Fixed once using trained E04 only, before any validation. Fresh initialization
    # is checked for scale/finite gradients but never trained or selected here.
    del model;torch.mps.empty_cache();fresh=new_model(cfg);fresh.eval()
    initial=[]
    for offset in range(0,3*cfg['batch_size'],cfg['batch_size']):
        initial.append(gradient_probe(fresh,make_batch(cache,windows,indices[offset:offset+cfg['batch_size']],0,cfg)[0]))
    for row in rows+initial:
        row['weighted_gradient_ratio']=coefficient*row['velocity_gradient_norm']/row['position_gradient_norm']
        row['weighted_loss_ratio']=coefficient*row['velocity_mse_m2_s2']/row['position_mse_m2']
    result={'velocity_weight':coefficient,'weight_units':'seconds_squared','target_gradient_ratio':cfg['calibration_target_gradient_ratio'],
        'rule':'0.25 * median(position gradient norm / velocity gradient norm) over 12 preselected training batches using frozen E04 weights. Conservative pilot heuristic, not an optimum or a tuned validation result.',
        'selection_seed':cfg['calibration_seed'],'window_indices':[int(i) for i in indices],
        'e04_probe':rows,'fresh_initialization_check':initial,'optimizer_updates':0,'validation_used':False,'test_used':False,
        'e04_checkpoint_sha256':sha(checkpoint),'reference_audit_sha256':sha(HERE/'results/reference_audit.json')}
    save(HERE/'results/calibration.json',result)
    cfg.update(velocity_weight=coefficient,diagnostic_thresholds=thresholds)
    save(HERE/'config.json',cfg)
    print(json.dumps({'velocity_weight':coefficient,'thresholds':thresholds,
        'reference_speed':audit['reference_speed_m_s'],'reference_acceleration':audit['reference_acceleration_m_s2'],
        'fresh_weighted_gradient_ratios':[r['weighted_gradient_ratio'] for r in initial]},indent=2),flush=True)


if __name__=='__main__':main()
