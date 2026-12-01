"""One bounded, Mac-first full-attention pilot. No automatic follow-up experiments."""
import math
import argparse
import platform
import sys
import time
import numpy as np
import torch
from common import ROOT, HERE, JOINT_NAMES, read, save, sha256, start_run, artifact, freeze_inputs
sys.path.insert(0, str(ROOT / 'src'))
from reconstruction.model import Reconstructor, position_mse


def new_model(config, device):
    torch.manual_seed(config['seed'])
    torch.mps.manual_seed(config['seed'])
    keys = ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']
    return Reconstructor(**{k: config[k] for k in keys}).to(device)


def optimizer(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                            weight_decay=config['weight_decay'])


def get_batch(x, y, valid, starts, context, device):
    indices = starts[:, None] + torch.arange(context)[None, :]
    return tuple(a[indices].to(device) for a in [x, y, valid])


def update(model, opt, batch, config):
    x, y, valid = batch
    opt.zero_grad(set_to_none=True)
    loss = position_mse(model(x), y, valid)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'],
                                         error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(norm.detach())


def benchmark(config, x, y, valid, device):
    model = new_model(config, device)
    opt = optimizer(model, config)
    count = len(x) - config['context'] + 1
    rng = torch.Generator().manual_seed(config['seed'])
    timings, allocated, driver = [], [], []
    warmup = config['benchmark_warmup_updates']
    total = warmup + config['benchmark_timed_updates']
    for index in range(total):
        torch.mps.synchronize()
        start = time.perf_counter()
        starts = torch.randint(count, (config['batch_size'],), generator=rng)
        batch = get_batch(x, y, valid, starts, config['context'], device)
        loss, gradient = update(model, opt, batch, config)
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        if index >= warmup:
            timings.append(elapsed)
        allocated.append(torch.mps.current_allocated_memory())
        driver.append(torch.mps.driver_allocated_memory())
    mean = float(np.mean(timings))
    result = {'parameters': sum(p.numel() for p in model.parameters()),
              'tokens_per_window': config['context'] * config['joints'],
              'logical_attention_scores_per_layer': config['batch_size'] * config['heads'] * (config['context'] * config['joints'])**2,
              'warmup_updates': warmup, 'timed_updates': len(timings),
              'mean_step_seconds': mean, 'median_step_seconds': float(np.median(timings)),
              'p95_step_seconds': float(np.percentile(timings, 95)),
              'windows_per_second': config['batch_size'] / mean,
              'estimated_training_seconds_excluding_evaluation': mean * config['max_updates'],
              'sampled_max_mps_allocated_mb': max(allocated)/1e6,
              'sampled_max_mps_driver_mb': max(driver)/1e6,
              'memory_definition': 'Maximum of synchronized step-boundary samples, not true intra-step peak.',
              'last_loss_m2': loss, 'last_gradient_norm': gradient,
              'implicit_cpu_fallback': False, 'device': str(device), 'precision': config['precision']}
    del model, opt, batch
    torch.mps.empty_cache()
    return result


@torch.no_grad()
def evaluate(model, x, y, valid, config, device):
    model.eval()
    context = config['context']
    windows = len(x) - context + 1
    accumulated = np.zeros(y.shape, dtype=np.float64)
    counts = np.zeros(len(x), dtype=np.int64)
    for offset in range(0, windows, config['batch_size']):
        starts = torch.arange(offset, min(windows, offset + config['batch_size']))
        inputs, _, _ = get_batch(x, y, valid, starts, context, device)
        prediction = model(inputs).cpu().numpy()
        for start, values in zip(starts.tolist(), prediction):
            accumulated[start:start+context] += values
            counts[start:start+context] += 1
    if not (counts > 0).all():
        raise ValueError('Evaluation left frames without predictions')
    prediction = accumulated / counts[:, None, None]
    truth, mask = y.numpy(), valid.numpy()
    error = prediction - truth
    metrics = {'coordinate_rmse_mm': float(np.sqrt(np.mean(error[mask]**2))*1000),
               'head_coordinate_rmse_mm': float(np.sqrt(np.mean(error[mask[:, 0], 0]**2))*1000),
               'body_coordinate_rmse_mm': float(np.sqrt(np.mean(error[:, 1:][mask[:, 1:]]**2))*1000),
               'per_joint_coordinate_rmse_mm': {name: float(np.sqrt(np.mean(error[mask[:, j], j]**2))*1000)
                                                for j, name in enumerate(JOINT_NAMES)}}
    model.train()
    return prediction.astype(np.float32), metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=str(HERE / 'config.json'))
    parser.add_argument('--run-name', type=str, default='E01-pilot')
    args = parser.parse_args()
    from pathlib import Path
    config_path = Path(args.config).resolve()
    config = read(config_path)
    if config['max_updates'] <= 0:
        raise ValueError('Training update budget must be positive')
    # The preparation configuration stays immutable; a longer training budget does
    # not invalidate the same cached detected inputs or their original provenance.
    prepared_config = read(HERE / 'config.json')
    allowed_changes = {'max_updates', 'evaluation_updates'}
    changed = {key for key in set(config) | set(prepared_config)
               if config.get(key) != prepared_config.get(key)}
    if changed - allowed_changes:
        raise ValueError(f'This E01 budget comparison must preserve other settings: {changed - allowed_changes}')
    manifest = read(HERE / 'cache/data_manifest.json')
    preparation = read(HERE / 'cache/preparation_run.json')
    if preparation['status'] != 'completed':
        raise RuntimeError('Frozen-detection preparation is incomplete')
    for relative, expected in manifest['files'].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f'Input/source changed after preparation: {relative}')
    data = np.load(HERE / 'cache/detected_training_clip.npz', allow_pickle=False)
    x, y, valid = (torch.from_numpy(data[k]) for k in ['x', 'y', 'valid'])
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac GPU unavailable; rerun with device access, not implicit CPU fallback')
    device = torch.device('mps')
    torch.set_num_threads(4)
    with start_run('pilot', config) as run:
        run.name = args.run_name
        out = HERE / 'runs' / run.id
        out.mkdir(parents=True)
        save(out / 'run.json', {'id': run.id, 'url': run.url, 'status': 'running'})
        refs = freeze_inputs(run)
        refs['configuration'] = artifact(run, 'e01-run-config', 'config', [config_path],
                                          {'max_updates': config['max_updates']})
        refs['data'] = preparation['inputs']['data']
        run.use_artifact(refs['data'])
        save(out / 'input_artifacts.json', refs)
        save(out / 'config.json', config)
        run.config.update({'hardware': platform.platform(), 'torch_version': torch.__version__,
                           'frame_count': len(x), 'window_count': len(x)-config['context']+1,
                           'fps': float(data['fps']), 'cpu_threads': torch.get_num_threads(),
                           'detector_preparation_run': preparation['run_url']})
        measured = benchmark(config, x, y, valid, device)
        save(out / 'benchmark.json', measured)
        run.summary.update({f'benchmark/{k}': v for k, v in measured.items()})
        print('BENCHMARK ' + str(measured), flush=True)
        if measured['estimated_training_seconds_excluding_evaluation'] > 3600 * config['local_runtime_limit_hours']:
            raise RuntimeError('Measured training projection exceeds local tolerance; discuss before proceeding')
        # Benchmark updates are discarded; this run begins from the declared fresh seed.
        model = new_model(config, device)
        opt = optimizer(model, config)
        rng = torch.Generator().manual_seed(config['seed'])
        mask = valid.numpy()
        constant = y.numpy().mean(axis=0, keepdims=True)
        baselines = {'zero_coordinate_rmse_mm': float(np.sqrt(np.mean(y.numpy()[mask]**2))*1000),
                     'constant_mean_pose_rmse_mm': float(np.sqrt(np.mean((y.numpy()-constant)[mask]**2))*1000)}
        run.summary.update({f'baseline/{k}': v for k, v in baselines.items()})
        history, evaluations = [], []
        begin = time.perf_counter()
        prediction, initial = evaluate(model, x, y, valid, config, device)
        evaluations.append({'update': 0, **initial})
        np.save(out / 'initial_prediction.npy', prediction)
        run.log({'update': 0, 'fit/coordinate_rmse_mm': initial['coordinate_rmse_mm'],
                 'fit/head_coordinate_rmse_mm': initial['head_coordinate_rmse_mm']}, step=0)
        print(f'INITIAL training-clip RMSE: {initial["coordinate_rmse_mm"]:.2f} mm; constant-pose baseline: {baselines["constant_mean_pose_rmse_mm"]:.2f} mm', flush=True)
        stopped_for_time = False
        for step in range(1, config['max_updates']+1):
            starts = torch.randint(len(x)-config['context']+1, (config['batch_size'],), generator=rng)
            batch = get_batch(x, y, valid, starts, config['context'], device)
            loss, gradient = update(model, opt, batch, config)
            elapsed = time.perf_counter() - begin
            record = {'update': step, 'training/loss_m2': loss, 'training/batch_rmse_mm': math.sqrt(loss)*1000,
                      'training/gradient_norm_before_clip': gradient, 'training/elapsed_seconds': elapsed}
            history.append(record)
            stopped_for_time = elapsed >= config['max_training_seconds']
            if step in config['evaluation_updates'] or stopped_for_time or step == config['max_updates']:
                prediction, metrics = evaluate(model, x, y, valid, config, device)
                evaluations.append({'update': step, **metrics})
                record.update({'fit/coordinate_rmse_mm': metrics['coordinate_rmse_mm'],
                               'fit/head_coordinate_rmse_mm': metrics['head_coordinate_rmse_mm'],
                               'fit/body_coordinate_rmse_mm': metrics['body_coordinate_rmse_mm']})
                print(f'UPDATE {step}: unique-frame training RMSE {metrics["coordinate_rmse_mm"]:.2f} mm, elapsed {elapsed:.1f}s', flush=True)
                if step == 500 and config['max_updates'] > 500:
                    # An audit checkpoint checks whether the longer run reproduces
                    # the first run at its original stopping point.
                    torch.save({'model_state_dict': {k: v.detach().cpu().clone()
                                                     for k, v in model.state_dict().items()},
                                'updates': step, 'config': config}, out / 'checkpoint_500.pt')
                    np.save(out / 'prediction_500.npy', prediction)
            if step % 10 == 0 or 'fit/coordinate_rmse_mm' in record:
                run.log(record, step=step)
            if stopped_for_time:
                break
        torch.mps.synchronize()
        elapsed = time.perf_counter() - begin
        final = evaluations[-1]
        np.savez_compressed(out / 'reconstruction.npz', prediction=prediction, target=y.numpy(),
                            valid=mask, fps=float(data['fps']))
        checkpoint = {'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'config': config, 'updates': step, 'input_artifacts': refs,
                      'scope': 'training-only one-clip pilot, no generalization claim'}
        torch.save(checkpoint, out / 'model.pt')
        result = {'run_id': run.id, 'run_url': run.url, 'preparation_run_url': preparation['run_url'],
                  'updates': step, 'stopped_for_time': stopped_for_time, 'training_wall_seconds_including_evaluation': elapsed,
                  'benchmark': measured, 'baselines': baselines, 'initial': initial, 'final': final,
                  'relative_rmse_reduction': 1-final['coordinate_rmse_mm']/initial['coordinate_rmse_mm'],
                  'beats_constant_pose': final['coordinate_rmse_mm'] < baselines['constant_mean_pose_rmse_mm'],
                  'frames': len(x), 'label_coverage': float(mask.mean()), 'cloud_spend_usd': 0,
                  'limitations': ['One training clip; no held-out generalization measurement.',
                                  'One seed, one capacity, one context; no architecture ranking.',
                                  'Markerless released labels and detector landmark mismatch remain sources of error.']}
        save(out / 'metrics.json', result)
        save(out / 'history.json', history)
        save(out / 'evaluations.json', evaluations)
        model_artifact = artifact(run, 'e01-reconstructor', 'model', [out / 'model.pt', out / 'config.json'])
        results_artifact = artifact(run, 'e01-results', 'results', [out / 'metrics.json', out / 'history.json',
                                                                  out / 'evaluations.json', out / 'benchmark.json', out / 'input_artifacts.json'])
        run.summary.update({'final/coordinate_rmse_mm': final['coordinate_rmse_mm'],
                            'final/head_coordinate_rmse_mm': final['head_coordinate_rmse_mm'],
                            'final/beats_constant_pose': result['beats_constant_pose'],
                            'final/updates': step, 'final/training_wall_seconds': elapsed,
                            'final/relative_rmse_reduction': result['relative_rmse_reduction'],
                            'cloud_spend_usd': 0})
        save(out / 'run.json', {'id': run.id, 'url': run.url, 'status': 'completed',
                                'model_artifact': model_artifact, 'results_artifact': results_artifact})
        save(HERE / 'latest_run.json', {'run_id': run.id, 'run_url': run.url, 'directory': str(out.relative_to(ROOT)), 'status': 'completed'})
        print(f'E01 COMPLETED: {run.url}', flush=True)


if __name__ == '__main__':
    main()
