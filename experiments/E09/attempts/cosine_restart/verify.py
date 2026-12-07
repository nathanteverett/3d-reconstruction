"""Mac integration check on training clips; no held-out data or persistent weights."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from train import HERE,BASE,CONTROL,AUGMENTATION_SOURCE,read,save,provenance,new_model,new_optimizer,update,make_batch
from data import read_manifest,ClipCache,EpochWindows
from inputs import OcclusionCache
from epoch_evaluation import evaluate
from training_ops import evaluate as old_evaluate
from checkpointing import save_checkpoint,restore_checkpoint
from protocol import records_for, load_baseline
from continuation import restore_parent, continuation_rate


def main():
    torch.set_num_threads(4)
    cfg=read(HERE/'config.json');identity=provenance(cfg)
    records=records_for(cfg,'train_set')
    cache=ClipCache(BASE/'cache/full_local',records,cfg['context'],capacity=64)
    cache.occlusions=OcclusionCache(AUGMENTATION_SOURCE/'cache',records,BASE/'cache/full_local')
    pilot=[]
    for r in records:
        if not any(p['action']==r['action'] for p in pilot):pilot.append(r)
        if len(pilot)==3:break
    control=load_baseline(cfg)
    control_cache=ClipCache(BASE/'cache/full_local',records,control.context,capacity=64)
    old=old_evaluate(control,control_cache,pilot,32,'mps')
    new=evaluate(control,control_cache,pilot,32,'mps',thresholds=cfg['diagnostic_thresholds'])
    difference=abs(old['coordinate_rmse_mm']-new['coordinate_rmse_mm'])
    if difference>1e-6:raise ValueError('Evaluator changes position metric')
    if abs(new['coordinate_rmse_mm']-new['temporal']['position_mm']['coordinate_rmse'])>1e-6:raise ValueError('Temporal scorer changes position metric')
    del control;torch.mps.empty_cache()
    model=new_model(cfg);optimizer=new_optimizer(model,cfg)
    parent_state=restore_parent(model,optimizer,cfg,'mps')
    assert parent_state['epoch']==5 and parent_state['update']==71615
    windows=EpochWindows(records,cfg['context'],cfg['seed']);order=windows.order(cfg['parent_epochs'])
    first=make_batch(cache,windows,order[:32],cfg['parent_epochs'],cfg)[0];second=make_batch(cache,windows,order[32:64],cfg['parent_epochs'],cfg)[0]
    old_alt=old_evaluate(model,cache,pilot,32,'mps')
    new_alt=evaluate(model,cache,pilot,32,'mps',thresholds=cfg['diagnostic_thresholds'])
    if abs(old_alt['coordinate_rmse_mm']-new_alt['coordinate_rmse_mm'])>1e-6:raise ValueError('Alternating scorer mismatch')
    first_step = cfg['parent_updates']+1
    for group in optimizer.param_groups:
        group['lr'] = continuation_rate(first_step,cfg)
    update(model,optimizer,first,cfg)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'checkpoint.pt'
        save_checkpoint(path,model,optimizer,{'update':first_step,'next_window':32},cfg,'mps',identity)
        for group in optimizer.param_groups:
            group['lr'] = continuation_rate(first_step+1,cfg)
        expected=update(model,optimizer,second,cfg)
        restored=new_model(cfg);opt=new_optimizer(restored,cfg)
        state=restore_checkpoint(path,restored,opt,cfg,'mps',identity)
        for group in opt.param_groups:
            group['lr'] = continuation_rate(state['update']+1,cfg)
        actual=update(restored,opt,second,cfg)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=0)
        for p,q in zip(model.parameters(),restored.parameters()):torch.testing.assert_close(p,q,rtol=0,atol=0)
    # Training-only peak-rate probe; all temporary weights are discarded.
    for group in optimizer.param_groups:
        group['lr'] = cfg['learning_rate']
    peak_probe = update(model,optimizer,first,cfg)
    if not np.isfinite(peak_probe).all():
        raise FloatingPointError('Peak-rate training probe is nonfinite')
    result={'training_clips':len(pilot),'validation_used':False,'test_used':False,
        'old_vs_new_position_rmse_difference_mm':difference,'new_temporal_metrics':new['temporal'],
        'alternating_position_metric_difference_mm':abs(old_alt['coordinate_rmse_mm']-new_alt['coordinate_rmse_mm']),
        'checkpoint_optimizer_next_update_exact_match':True,'restored_next_window':state['next_window'],
        'peak_rate_probe_finite':True,'peak_rate_probe_learning_rate':cfg['learning_rate'],
        'candidate_context':cfg['context'],'baseline_context':87,
        'model_parameters':sum(p.numel() for p in model.parameters()),'weights_discarded':True,'provenance':identity}
    save(HERE/'results/integration_verification.json',result)
    print({'position_metric_difference_mm':difference,'checkpoint_resume_exact':True,'parameters':result['model_parameters']},flush=True)


if __name__=='__main__':main()
