"""Training-only fixed acceleration coefficient and diagnostic spike threshold."""
import json
import numpy as np
import torch
from train import HERE, BASE, CONTROL, AUGMENTATION_SOURCE, read, save, sha, new_model, make_batch
from data import ClipCache, EpochWindows, read_manifest
from inputs import OcclusionCache
from reconstruction.model import position_mse
from losses import velocity_mse, acceleration_penalty
from evaluate_final import predict
from diagnostics import errors


def probe(model,batch,cfg):
    x,y,valid,fps=(torch.from_numpy(a).to('mps') for a in batch)
    pred=model(x)
    p=position_mse(pred,y,valid);v,_=velocity_mse(pred,y,valid,fps)
    a,_=acceleration_penalty(pred,valid,fps)
    base=p+cfg['velocity_weight']*v
    params=list(model.parameters())
    gb=torch.autograd.grad(base,params,retain_graph=True)
    ga=torch.autograd.grad(a,params)
    bn=torch.sqrt(sum(g.square().sum() for g in gb));an=torch.sqrt(sum(g.square().sum() for g in ga))
    row={'position_mse_m2':float(p.detach()),'velocity_mse_m2_s2':float(v.detach()),
         'base_objective_m2':float(base.detach()),'acceleration_penalty_m2_s4':float(a.detach()),
         'base_gradient_norm':float(bn),'acceleration_gradient_norm':float(an),
         'gradient_cosine':float(sum((b*c).sum() for b,c in zip(gb,ga))/(bn*an))}
    if not all(np.isfinite(v) for v in row.values()) or min(row['base_gradient_norm'],row['acceleration_gradient_norm'])<=0:
        raise ValueError('Nonfinite or zero calibration scale')
    return row


def main():
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
    cfg=read(HERE/'config.json');records=read_manifest(BASE/'cache/clip_manifest.json','train_set')
    cache=ClipCache(BASE/'cache/full_local',records,cfg['context'],capacity=len(records))
    cache.occlusions=OcclusionCache(AUGMENTATION_SOURCE/'cache',records,BASE/'cache/full_local')
    windows=EpochWindows(records,cfg['context'],cfg['seed'])
    indices=np.random.default_rng(cfg['calibration_seed']).choice(len(windows),cfg['calibration_batches']*cfg['batch_size'],replace=False)
    checkpoint=CONTROL/'runs/7454f0c0/best.pt'
    if sha(checkpoint)!=cfg['baseline_checkpoint_sha256']:raise ValueError('Baseline changed')
    model=new_model(cfg);model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model']);model.eval()
    rows=[]
    for offset in range(0,len(indices),cfg['batch_size']):
        row=probe(model,make_batch(cache,windows,indices[offset:offset+cfg['batch_size']],0,cfg)[0],cfg)
        rows.append(row);print(json.dumps({'calibration_batch':len(rows),**row}),flush=True)
    nominal=float(cfg['calibration_target_gradient_ratio']*np.median([r['base_gradient_norm']/r['acceleration_gradient_norm'] for r in rows]))
    pilot=[]
    for r in records:
        if not any(p['action']==r['action'] for p in pilot):pilot.append(r)
    velocity=[];sample=[]
    for r in pilot:
        x,y,valid=cache.load(r['video']);pred=predict(model,x,cfg['evaluation_batch_size'])
        v=errors(pred,y,valid,r['fps'])[1];velocity.append(v[np.isfinite(v)])
        import hashlib
        sample.append({'video_sha256':hashlib.sha256(r['video'].encode()).hexdigest(),'action':r['action'],'frames':len(x),'fps':r['fps']})
        print(json.dumps({'spike_calibration_clips':len(sample),'total':len(pilot)}),flush=True)
    threshold=float(np.percentile(np.concatenate(velocity),99))
    del model;torch.mps.empty_cache()
    fresh=new_model(cfg);fresh.eval();initial=[]
    for offset in range(0,3*cfg['batch_size'],cfg['batch_size']):
        initial.append(probe(fresh,make_batch(cache,windows,indices[offset:offset+cfg['batch_size']],0,cfg)[0],cfg))
    cap=float(cfg['calibration_fresh_gradient_cap']*min(r['base_gradient_norm']/r['acceleration_gradient_norm'] for r in initial))
    coefficient=min(nominal,cap)
    for r in rows+initial:
        r['weighted_gradient_ratio']=coefficient*r['acceleration_gradient_norm']/r['base_gradient_norm']
        r['weighted_loss_ratio']=coefficient*r['acceleration_penalty_m2_s4']/r['base_objective_m2']
    result={'acceleration_weight':coefficient,'weight_units':'seconds_to_fourth_power','nominal_weight':nominal,
        'fresh_safety_cap_weight':cap,'target_gradient_ratio':cfg['calibration_target_gradient_ratio'],
        'rule':'Training-only 12-batch median ratio at frozen E05, target 0.10; capped at 0.25 base-gradient ratio on each of 3 fresh probes. No validation tuning.',
        'selection_seed':cfg['calibration_seed'],'window_indices':[int(i) for i in indices],
        'e05_probe':rows,'fresh_initialization_check':initial,'optimizer_updates':0,'validation_used':False,'test_used':False,
        'baseline_checkpoint_sha256':sha(checkpoint),'spike_threshold_mm_s':threshold,
        'spike_threshold_rule':'P99 E05 Euclidean velocity error on one first-manifest training clip per action; original inputs and stitched outputs.',
        'spike_threshold_samples':sample,'spike_threshold_valid_pairs':sum(len(v) for v in velocity)}
    save(HERE/'results/calibration.json',result)
    (HERE/'results/reference_audit.json').write_bytes((CONTROL/'results/reference_audit.json').read_bytes())
    cfg['acceleration_weight']=coefficient;cfg['diagnostic_thresholds']['velocity_error_spike_mm_s']=threshold
    save(HERE/'config.json',cfg)
    print(json.dumps({'acceleration_weight':coefficient,'spike_threshold_mm_s':threshold,'fresh_ratios':[r['weighted_gradient_ratio'] for r in initial]}),flush=True)


if __name__=='__main__':main()
