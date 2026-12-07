"""Measure the agreed reconstructor locally; discard all benchmark weights."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from data import ClipCache, GroupWindowSampler, audit_cache, read_manifest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'src'))
from reconstruction.model import Reconstructor, position_mse

PILOT = {'data/train_set/S1/Axel_10_cam_1.mp4', 'data/train_set/S3/Running_0_cam_2.mp4',
         'data/train_set/S5/Discus_10_cam_1.mp4'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', choices=['pilot', 'full'], default='pilot')
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--log-wandb', action='store_true')
    args = parser.parse_args()
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Requires Mac GPU access without implicit CPU fallback')
    torch.set_num_threads(4)
    config = json.loads((ROOT/'experiments/E01/config.json').read_text())
    records = read_manifest(HERE/'cache/clip_manifest.json', 'train_set')
    if args.scope == 'pilot':
        records = [r for r in records if r['video'] in PILOT]
        if {r['video'] for r in records} != PILOT:
            raise ValueError('Pilot identity mismatch')
    root = args.cache_root or HERE/('cache/pilot_download' if args.scope == 'pilot' else 'cache/full_local')
    cache = ClipCache(root, records, context=config['context'])
    coverage = audit_cache(cache)
    if not coverage['cache_ready']:
        raise RuntimeError(f'Cache failed verification: {coverage}')
    torch.manual_seed(config['seed'])
    torch.mps.manual_seed(config['seed'])
    model_keys = ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']
    model = Reconstructor(**{k: config[k] for k in model_keys}).to('mps')
    opt = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    sampler = GroupWindowSampler(records, config['context'], config['seed'])
    warmup, measured = 5, 20
    timings, allocated, driver = [], [], []
    for index in range(warmup+measured):
        torch.mps.synchronize()
        begin = time.perf_counter()
        batch = cache.batch(sampler.sample(config['batch_size']))
        x, y, valid = (torch.from_numpy(a).to('mps') for a in batch)
        opt.zero_grad(set_to_none=True)
        loss = position_mse(model(x), y, valid)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite benchmark loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
        opt.step()
        torch.mps.synchronize()
        if index >= warmup:
            timings.append(time.perf_counter()-begin)
        allocated.append(torch.mps.current_allocated_memory())
        driver.append(torch.mps.driver_allocated_memory())
    # Exercise all pilot windows; full-cache mode bounds this timing to the same
    # three training views. This is throughput, not a selected evaluation protocol.
    model.eval()
    forward_windows = 0
    torch.mps.synchronize()
    begin = time.perf_counter()
    with torch.no_grad():
        for r in records:
            if r['video'] not in PILOT:
                continue
            count = r['expected_frames_from_metadata']-config['context']+1
            for start in range(0, count, config['batch_size']):
                selections = [(r['video'], s) for s in range(start, min(count, start+config['batch_size']))]
                bx, _, _ = cache.batch(selections)
                model(torch.from_numpy(bx).to('mps')).cpu().numpy()
                forward_windows += len(selections)
    torch.mps.synchronize()
    forward_seconds = time.perf_counter()-begin
    mean = float(np.mean(timings))
    inventory = json.loads((HERE/'results/release_inventory.json').read_text())
    validation_windows = inventory['partitions']['valid_set']['full_windows_T27']
    result = {'scope': args.scope, 'hardware': platform.platform(), 'torch_version': torch.__version__,
              'device': 'mps', 'precision': 'float32', 'cpu_fallback': False,
              'training_started': False, 'benchmark_weights_discarded': True,
              'cache_coverage': coverage, 'contract_sha256': cache.contract,
              'model': {k: config[k] for k in model_keys}, 'batch_size': config['batch_size'],
              'seed': config['seed'], 'sampler': 'uniform_group_then_camera_then_contiguous_window',
              'parameters': sum(p.numel() for p in model.parameters()),
              'warmup_updates': warmup, 'timed_updates': measured,
              'mean_step_seconds': mean, 'median_step_seconds': float(np.median(timings)),
              'p95_step_seconds': float(np.percentile(timings, 95)),
              'windows_per_second': config['batch_size']/mean,
              'projected_minutes_per_10000_updates_excluding_evaluation': mean*10000/60,
              'forward_windows': forward_windows, 'forward_seconds': forward_seconds,
              'projected_full_validation_forward_seconds_stride1': forward_seconds/forward_windows*validation_windows,
              'sampled_max_mps_allocated_mb': max(allocated)/1e6,
              'sampled_max_mps_driver_mb': max(driver)/1e6,
              'limits': ['A short throughput check, not a learning experiment or chosen update budget.',
                         'Pilot cache fits in RAM; full working-set I/O needs a new measurement.',
                         'Validation projection excludes stitching and metrics; evaluation stride remains open.',
                         'Memory sampled at update boundaries, not a true intra-step peak.']}
    out = HERE/'results'/f'mac_training_preparation_{args.scope}.json'
    out.write_text(json.dumps(result, indent=2)+'\n')
    if args.log_wandb:
        import wandb
        os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
        with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], group='E10',
                        name=f'E10-Mac-training-preparation-{args.scope}', job_type='preparation-benchmark',
                        dir=str(HERE), config={k: result[k] for k in ['scope', 'model', 'batch_size', 'seed', 'sampler', 'contract_sha256']},
                        settings=wandb.Settings(disable_git=True, x_disable_stats=True)) as run:
            run.summary.update({k: v for k, v in result.items() if isinstance(v, (int, float, bool))})
            artifact = wandb.Artifact('e10-training-preparation', type='plan-source-and-results')
            for path in [HERE/'PLAN.md', ROOT/'ROADMAP.md', HERE/'data.py', Path(__file__),
                         HERE/'audit_split.py', HERE/'results/split_preparation.json', out,
                         ROOT/'tests/test_e10_data.py', ROOT/'src/reconstruction/model.py', ROOT/'experiments/E01/config.json']:
                artifact.add_file(str(path), name=str(path.relative_to(ROOT)))
            saved = run.log_artifact(artifact)
            saved.wait(timeout=60)
            (HERE/'training_preparation_run.json').write_text(json.dumps({'id': run.id, 'url': run.url,
                'artifact': saved.qualified_name, 'status': 'completed', 'training_started': False}, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
