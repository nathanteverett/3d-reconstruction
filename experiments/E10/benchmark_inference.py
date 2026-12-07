"""Synchronized inference-only timing of the frozen E02 model on cached inputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reconstruction.model import Reconstructor


@torch.inference_mode()
def main():
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU required')
    torch.set_num_threads(4)
    checkpoint=HERE/'runs/ba9b8d61/best.pt'
    cp=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=cp['config']
    expected=json.loads((HERE/'results/run_1_completion_verification.json').read_text())['files']['best.pt']['sha256']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint changed')
    for name,digest in cp['provenance']['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen code changed')
    model=Reconstructor(**{k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    model.load_state_dict(cp['model']);model=model.eval().requires_grad_(False).to('mps')
    with np.load(HERE/'cache/personal_IMG_6066/frontend.npz') as d:x=d['x']
    if not np.isfinite(x).all():raise ValueError('Benchmark expects the verified complete personal cache')
    context=config['context'];windows=len(x)-context+1
    batches={n:np.stack([x[i:i+context] for i in range(n)]) for n in [1,32]}
    result={'run_id':'ba9b8d61','checkpoint_sha256':expected,'device':'mps','precision':'float32',
            'context':context,'joints':config['joints'],'parameters':sum(p.numel() for p in model.parameters()),
            'torch_version':torch.__version__,'weights_changed':False,'training_performed':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'batch_measurements':[]}
    for size,iterations in [(1,60),(32,30)]:
        bx=batches[size]
        for _ in range(10):model(torch.from_numpy(bx).to('mps')).cpu().numpy()
        times=[]
        for _ in range(iterations):
            torch.mps.synchronize();began=time.perf_counter()
            p=model(torch.from_numpy(bx).to('mps')).cpu().numpy()
            torch.mps.synchronize();times.append(time.perf_counter()-began)
        if not np.isfinite(p).all():raise ValueError('Nonfinite benchmark output')
        result['batch_measurements'].append({'batch_size':size,'warmup_calls':10,'timed_calls':iterations,
            'mean_ms':float(np.mean(times)*1000),'median_ms':float(np.median(times)*1000),
            'p95_ms':float(np.percentile(times,95)*1000),'windows_per_second':float(size/np.mean(times)),
            'scope':'CPU input tensor -> GPU forward -> CPU output, synchronized. Excludes window packing, overlap averaging and 2D extraction.'})

    def whole_clip():
        total=np.zeros((len(x),13,3),dtype=np.float64)
        coverage=np.zeros(len(x),dtype=np.int64)
        for offset in range(0,windows,32):
            starts=range(offset,min(offset+32,windows))
            bx=np.stack([x[s:s+context] for s in starts])
            p=model(torch.from_numpy(bx).to('mps')).cpu().numpy()
            for s,value in zip(starts,p):total[s:s+context]+=value;coverage[s:s+context]+=1
        if np.any(coverage==0):raise ValueError('Frame omitted')
        return total/coverage[:,None,None]

    whole_clip()  # Warm every batch shape, including the final partial batch.
    times=[]
    for _ in range(3):
        torch.mps.synchronize();began=time.perf_counter()
        p=whole_clip();torch.mps.synchronize();times.append(time.perf_counter()-began)
    with np.load(HERE/'cache/personal_IMG_6066/reconstruction.npz') as saved:
        difference=float(np.max(np.abs(p-saved['prediction'])))
    if difference>1e-5:raise ValueError('Benchmark reconstruction differs from the demo')
    result['whole_cached_clip']={'frames':len(x),'windows':windows,'batch_size':32,'timed_repetitions':3,
        'seconds':times,'mean_seconds':float(np.mean(times)),
        'unique_source_frames_per_second':float(len(x)/np.mean(times)),
        'amortized_ms_per_unique_source_frame':float(np.mean(times)/len(x)*1000),
        'prediction_max_abs_difference_from_demo_m':difference,
        'scope':'Cached 2D arrays -> packed windows -> GPU forward -> CPU transfer -> uniform overlap averaging. No 2D extraction, loading, rendering or disagreement diagnostic.'}
    frontend=json.loads((HERE/'cache/personal_IMG_6066/frontend_manifest.json').read_text())
    result['observed_personal_frontend']={'frames':frontend['frames'],'batch_size':frontend['batch_size'],
        'seconds':frontend['elapsed_seconds'],'frames_per_second':frontend['frames']/frontend['elapsed_seconds'],
        'amortized_ms_per_frame':frontend['elapsed_seconds']/frontend['frames']*1000,
        'scope':'Previously measured real-clip decode/preprocessing/person detection/pose extraction/cache save; excludes model load.'}
    result['combined_stage_estimate']={'seconds':frontend['elapsed_seconds']+float(np.mean(times)),
        'frames_per_second':len(x)/(frontend['elapsed_seconds']+float(np.mean(times))),
        'note':'Sum of separately measured stages, not a newly measured live end-to-end latency. Excludes loading and rendering.'}
    result['lookahead']={'all_overlapping_windows_future_frames':context-1,
        'seconds_at_30fps':(context-1)/30,'seconds_at_60fps':(context-1)/60,
        'note':'Finalizing a frame with the existing all-window averaging policy requires its last contributing window; live camera-to-output latency has not been measured.'}
    result['limitations']=['Short warm inference measurements on one Mac and cached clip; concurrent load and thermal state can change timings.',
        'Throughput and amortized processing time are not live frame latency.',
        'Batch-1 timing is per complete 27-frame window, not per independently reconstructed source frame.',
        'Repeated inference only; no weight updates or new aggregate accuracy evaluation.']
    path=HERE/'results/mac_inference_benchmark.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
