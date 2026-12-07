"""Bounded local timing only; no retained weights, validation selection, or next run."""
from pathlib import Path
import sys,json,time,math,gc
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
sys.path.insert(0,str(ROOT/'experiments/E07'))
from train import read,new_model,new_optimizer,make_batch,update,sha
import argparse
from data import ClipCache,EpochWindows,read_manifest
from inputs import OcclusionCache
from evaluate_final import predict

def save(value):
 (HERE/'timings.json').write_text(json.dumps(value,indent=2)+'\n')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--timed-updates',type=int,default=25);args=parser.parse_args()
 if not 25<=args.timed_updates<=100:raise ValueError('Bounded timing only')
 torch.set_num_threads(4)
 if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
 cfg=read(ROOT/'experiments/E07/config.json')
 records=read_manifest(ROOT/'experiments/E02/cache/clip_manifest.json','train_set')
 valid=read_manifest(ROOT/'experiments/E02/cache/clip_manifest.json','valid_set')
 result={'scope':'Training-only feasibility probes, discarded weights; no architectural choice or numbered experiment.',
  'validation_used':False,'test_used':False,'baseline_recipe':'E07', 'config_sha256':sha(ROOT/'experiments/E07/config.json'),
  'measurements':[], 'caveats':['25 timed updates after five warmups; may differ under sustained thermal load.',
  'Evaluation uses three training clips, never held-out targets; throughput depends on concurrent applications and thermals.',
  'Clips shorter than candidate context omitted ONLY for this timing projection; training policy remains unresolved.',
  'Longer context changes stride-one window count and total frame exposures even at five epochs.']}
 for context,blocks in [(27,4),(39,4),(54,4),(81,4)]:
  eligible=[r for r in records if r['expected_frames_from_metadata']>=context]
  excluded=[r for r in records if r['expected_frames_from_metadata']<context]
  config={**cfg,'context':context,'blocks':blocks}
  cache=ClipCache(ROOT/'experiments/E02/cache/full_local',eligible,context,capacity=128)
  cache.occlusions=OcclusionCache(ROOT/'experiments/E04/cache',eligible,ROOT/'experiments/E02/cache/full_local')
  windows=EpochWindows(eligible,context,config['seed']);order=windows.order(0)
  model=new_model(config);optimizer=new_optimizer(model,config);times=[];memory=[]
  for i in range(5+args.timed_updates):
   torch.mps.synchronize();start=time.perf_counter()
   batch=make_batch(cache,windows,order[i*32:(i+1)*32],0,config)[0]
   update(model,optimizer,batch,config);torch.mps.synchronize()
   if i>=5:times.append(time.perf_counter()-start)
   memory.append(torch.mps.driver_allocated_memory())
  pilot=[]
  for r in eligible:
   if not any(p['action']==r['action'] for p in pilot):pilot.append(r)
   if len(pilot)==3:break
  t0=time.perf_counter();evaluated=0
  for r in pilot:
   x,_,_=cache.load(r['video']);predict(model,x,32);evaluated+=len(x)-context+1
  torch.mps.synchronize();eval_per_window=(time.perf_counter()-t0)/evaluated
  # Include prior E07 measured metric/stitching overhead using a conservative
  # allowance. This is feasibility, not the final prelaunch benchmark.
  train_updates=math.ceil(len(windows)/32)
  val_windows=sum(max(0,r['expected_frames_from_metadata']-context+1) for r in valid)
  val_sec=eval_per_window*val_windows*1.2
  train_hours=float(np.mean(times))*train_updates*5/3600
  # Final comparison: three candidate conditions plus three baseline conditions.
  baseline_val_seconds=read(ROOT/'experiments/E07/results/mac_training_batch32.json')['validation_minutes_per_epoch']*60
  final_sec=3*val_sec+3*baseline_val_seconds
  hours=train_hours+(5*val_sec+final_sec)/3600
  row={'context':context,'blocks':blocks,'batch_size':32,'parameters':sum(p.numel() for p in model.parameters()),
   'training_windows':len(windows),'updates_per_epoch':train_updates,'omitted_short_training_clips':len(excluded),
   'omitted_short_training_frames':sum(r['expected_frames_from_metadata'] for r in excluded),
   'mean_update_s':float(np.mean(times)),'median_update_s':float(np.median(times)),
   'windows_per_second':32/float(np.mean(times)),'sampled_driver_memory_GiB':max(memory)/2**30,
   'estimated_training_hours_five_epochs':train_hours,'estimated_validation_minutes_per_epoch':val_sec/60,
   'estimated_total_hours_including_final_comparison':hours,'estimated_hours_with_20_percent_margin':hours*1.2,
   'timed_updates':args.timed_updates,'weights_discarded':True}
  result['measurements'].append(row);save(result);print(json.dumps(row),flush=True)
  del model,optimizer,cache;gc.collect();torch.mps.empty_cache()

if __name__=='__main__':main()
