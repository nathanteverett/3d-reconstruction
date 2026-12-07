"""One full-data baseline: shuffled epochs, unweighted MSE, local checkpoint recovery."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time
import uuid

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'src'))
from reconstruction.model import Reconstructor, position_mse
from checkpointing import save_checkpoint, restore_checkpoint
from data import ClipCache, EpochWindows, audit_cache, read_manifest
from training_ops import learning_rate, evaluate


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_model(config):
    torch.manual_seed(config['seed'])
    torch.mps.manual_seed(config['seed'])
    return Reconstructor(**{k: config[k] for k in ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']}).to('mps')


def new_optimizer(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])


def update(model, optimizer, batch, config):
    x, y, valid = (torch.from_numpy(a).to('mps') for a in batch)
    optimizer.zero_grad(set_to_none=True)
    loss = position_mse(model(x), y, valid)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(gradient), int(valid.sum())*3


def benchmark(config, cache, records, windows, measured_updates=20):
    model = new_model(config)
    optimizer = new_optimizer(model, config)
    order = windows.order(0)
    times, memory = [], []
    if not 20 <= measured_updates <= 500:
        raise ValueError('Benchmark length must be between 20 and 500 timed updates')
    for index in range(5+measured_updates):
        indices = order[index*config['batch_size']:(index+1)*config['batch_size']]
        torch.mps.synchronize()
        start = time.perf_counter()
        update(model, optimizer, cache.batch(windows.selections(indices)), config)
        torch.mps.synchronize()
        if index >= 5:
            times.append(time.perf_counter()-start)
        memory.append(torch.mps.driver_allocated_memory())
    # Includes CPU accumulation and metric calculations on three representative
    # training clips. It does not consume validation or test prediction errors.
    names = {'data/train_set/S1/Axel_10_cam_1.mp4', 'data/train_set/S3/Running_0_cam_2.mp4',
             'data/train_set/S5/Discus_10_cam_1.mp4'}
    pilot = [r for r in records if r['video'] in names]
    if len(pilot) != 3:
        raise ValueError('Benchmark clip identities changed')
    begin = time.perf_counter()
    result = evaluate(model, cache, pilot, config['evaluation_batch_size'], 'mps')
    torch.mps.synchronize()
    evaluation_seconds = time.perf_counter()-begin
    per_window = evaluation_seconds/result['windows']
    audit = read(HERE/'results/split_preparation.json')['partitions']
    training_seconds = float(np.mean(times))*config['total_updates']
    validation_seconds = per_window*audit['valid_set']['windows_T27']
    test_seconds = per_window*audit['test_set']['windows_T27']
    total = training_seconds+config['epochs']*validation_seconds+test_seconds
    measured = {'hardware': platform.platform(), 'device': 'mps', 'torch_version': torch.__version__,
        'batch_size': config['batch_size'], 'training_windows': len(windows),
        'updates_per_epoch': math.ceil(len(windows)/config['batch_size']),
        'timed_updates': len(times), 'mean_step_seconds': float(np.mean(times)),
        'windows_per_second': config['batch_size']/float(np.mean(times)),
        'training_minutes_per_epoch': training_seconds/config['epochs']/60,
        'validation_minutes_per_epoch': validation_seconds/60,
        'projected_total_hours_including_final_test': total/3600,
        'projected_total_hours_with_20_percent_margin': total*1.2/3600,
        'sampled_driver_memory_MB': max(memory)/1e6,
        'recommended_GPU_working_set_GiB': torch.mps.recommended_max_memory()/2**30,
        'resident_training_arrays_MB': sum(sum(a.nbytes for a in arrays) for arrays in cache.memory.values())/1e6,
        'weights_discarded': True, 'training_started': False,
        'limitations': ['Short timing; sustained thermal load and other apps can change throughput.',
                       'Memory sampled after updates, not a measured within-update peak.',
                       'Evaluation extrapolated from three training views; includes stitching and metrics.']}
    del model, optimizer
    torch.mps.empty_cache()
    return measured


def provenance(config):
    paths = [Path(__file__), HERE/'data.py', HERE/'training_ops.py', HERE/'checkpointing.py',
             ROOT/'src/reconstruction/model.py']
    return {'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
            'prepared_contract_sha256': config['prepared_contract_sha256'],
            'file_index_sha256': config['file_index_sha256'],
            'split_manifest_sha256': sha(HERE/'cache/clip_manifest.json')}


def snapshot(run, config, identity, out):
    import wandb
    package = wandb.Artifact('e10-full-data-run-inputs', type='training-plan-source-and-data-provenance')
    paths = [HERE/'PLAN.md', ROOT/'ROADMAP.md', HERE/'config.json',
             HERE/'prepare_training_cache.py', HERE/'review_source_overlap.py',
             HERE/'results/training_cache_audit.json', HERE/'results/source_overlap_content_review.json',
             HERE/'results/mac_training_batch32.json']
    paths += [ROOT/p for p in identity['source_sha256']]
    paths += [ROOT/'tests/test_e10_training.py']
    for path in paths:
        destination = out/'source_snapshot'/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        package.add_file(str(destination), name=str(path.relative_to(ROOT)))
    # Raw arrays, footage, file-level metadata, and source identities stay local.
    save(out/'data_provenance.json', identity)
    package.add_file(str(out/'data_provenance.json'), name='data_provenance.json')
    saved = run.log_artifact(package)
    saved.wait(timeout=90)
    return saved.qualified_name


def log_evaluation(run, prefix, metrics, step, epoch):
    values = {f'{prefix}/coordinate_rmse_mm': metrics['coordinate_rmse_mm'],
        f'{prefix}/mean_action_rmse_mm': metrics['mean_action_rmse_mm'],
        f'{prefix}/mean_recording_group_rmse_mm': metrics['mean_recording_group_rmse_mm'],
        'update': step, 'epoch': epoch}
    values.update({f'{prefix}/action/{name}/rmse_mm': value['coordinate_rmse_mm']
                   for name, value in metrics['per_action'].items()})
    run.log(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-only', action='store_true')
    parser.add_argument('--benchmark-updates', type=int, default=20)
    parser.add_argument('--resume-run')
    args = parser.parse_args()
    config = read(HERE/'config.json')
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Mac GPU is required; CPU fallback is disabled')
    torch.set_num_threads(4)
    manifest = HERE/'cache/clip_manifest.json'
    root = HERE/'cache/full_local'
    if sha(manifest) != config['split_manifest_sha256']:
        raise ValueError('Split manifest changed')
    if read(root/'contract.json')['sha256'] != config['prepared_contract_sha256'] or sha(root/'file_index.json') != config['file_index_sha256']:
        raise ValueError('Prepared data version changed')
    if not read(HERE/'results/source_overlap_content_review.json')['label_content_screen_passed']:
        raise ValueError('Source overlap review requires attention')
    records = read_manifest(manifest, 'train_set')
    cache = ClipCache(root, records, config['context'], capacity=len(records))
    audit = audit_cache(cache)
    if not audit['cache_ready']:
        raise ValueError(f'Training inputs failed verification: {audit}')
    windows = EpochWindows(records, config['context'], config['seed'])
    updates_per_epoch = math.ceil(len(windows)/config['batch_size'])
    if updates_per_epoch*config['epochs'] != config['total_updates']:
        raise ValueError('Epoch length differs from planned update budget')
    identity = provenance(config)
    if args.benchmark_only:
        measured = benchmark(config, cache, records, windows, args.benchmark_updates)
        measured['provenance'] = identity
        measured['config_sha256'] = sha(HERE/'config.json')
        save(HERE/'results/mac_training_batch32.json', measured)
        print(json.dumps(measured, indent=2), flush=True)
        return
    measured = read(HERE/'results/mac_training_batch32.json')
    if measured['provenance'] != identity or measured['config_sha256'] != sha(HERE/'config.json'):
        raise ValueError('Benchmark does not match this training implementation/configuration')
    if measured['projected_total_hours_with_20_percent_margin'] > config['local_runtime_limit_hours']:
        raise RuntimeError('Measured run exceeds local runtime preference; discuss before starting')
    valid_records = read_manifest(manifest, 'valid_set')
    valid_cache = ClipCache(root, valid_records, config['context'], capacity=len(valid_records))
    if not audit_cache(valid_cache)['cache_ready']:
        raise ValueError('Validation cache failed verification')
    import wandb
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    run_id = args.resume_run or uuid.uuid4().hex[:8]
    if not run_id.isalnum():
        raise ValueError('Invalid local W&B run ID')
    out = HERE/'runs'/run_id
    if not args.resume_run and out.exists():
        raise ValueError('Run output already exists')
    if args.resume_run and (out/'run.json').exists() and read(out/'run.json')['status'] == 'completed':
        raise ValueError('This run has already completed; do not repeat final testing')
    out.mkdir(parents=True, exist_ok=True)
    model = new_model(config)
    optimizer = new_optimizer(model, config)
    state = {'epoch': 0, 'next_window': 0, 'update': 0, 'active_seconds': 0.,
             'best_validation_rmse_mm': None, 'best_epoch': None, 'history': [],
             'epoch_sse': 0., 'epoch_coordinates': 0, 'input_artifact': None}
    if args.resume_run:
        state = restore_checkpoint(out/'latest.pt', model, optimizer, config, 'mps', identity)
        if state.get('completed'):
            raise ValueError('This run has already completed')
    requested_stop = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda sig, frame: requested_stop.append(sig))
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], group='E10',
        id=run_id, resume='must' if args.resume_run else 'never', job_type='full-data-training',
        name='Full-data baseline — run 1 (E10)', dir=str(HERE), config=config,
        settings=wandb.Settings(disable_git=True, init_timeout=90)) as run:
        run.define_metric('update')
        run.define_metric('training/*', step_metric='update')
        run.define_metric('validation/*', step_metric='update')
        if not args.resume_run:
            state['input_artifact'] = snapshot(run, config, identity, out)
            save(out/'config.json', config)
            save_checkpoint(out/'latest.pt', model, optimizer, state, config, 'mps', identity)
        run.summary.update({'status': 'running', 'parameters': sum(p.numel() for p in model.parameters()),
                            'training_windows_per_epoch': len(windows), 'benchmark': measured})
        launch = {'id': run.id, 'url': run.url, 'pid': os.getpid(), 'status': 'running',
                  'config_sha256': sha(HERE/'config.json'), 'input_artifact': state['input_artifact']}
        save(HERE/'training_run.json', launch)
        save(out/'run.json', launch)
        print(json.dumps(launch), flush=True)

        def status(phase):
            save(out/'status.json', {'phase': phase, 'epoch': state['epoch'],
                 'update': state['update'], 'next_window': state['next_window'],
                 'active_seconds': state['active_seconds'], 'best_epoch': state['best_epoch'],
                 'best_validation_rmse_mm': state['best_validation_rmse_mm']})

        def checkpoint():
            save_checkpoint(out/'latest.pt', model, optimizer, state, config, 'mps', identity)

        try:
            for epoch in range(state['epoch'], config['epochs']):
                order = windows.order(epoch)
                model.train()
                for offset in range(state['next_window'], len(windows), config['batch_size']):
                    began = time.monotonic()
                    step = state['update']+1
                    rate = learning_rate(step, config['total_updates'], config['warmup_updates'],
                                         config['learning_rate'], config['minimum_learning_rate'])
                    for group in optimizer.param_groups:
                        group['lr'] = rate
                    indices = order[offset:offset+config['batch_size']]
                    loss, gradient, coordinates = update(model, optimizer, cache.batch(windows.selections(indices)), config)
                    state['active_seconds'] += time.monotonic()-began
                    state.update(update=step, next_window=offset+len(indices))
                    state['epoch_sse'] += loss*coordinates
                    state['epoch_coordinates'] += coordinates
                    if step % 100 == 0 or offset == 0 or state['next_window'] == len(windows):
                        record = {'update': step, 'epoch': epoch+state['next_window']/len(windows),
                            'training/loss_m2': loss, 'training/batch_rmse_mm': math.sqrt(loss)*1000,
                            'training/learning_rate': rate, 'training/gradient_norm_before_clip': gradient,
                            'training/active_seconds': state['active_seconds']}
                        run.log(record)
                        status('training')
                        print(json.dumps(record), flush=True)
                    stopping = requested_stop or state['active_seconds'] >= config['local_runtime_limit_hours']*3600
                    if step % config['checkpoint_every_updates'] == 0 or stopping:
                        checkpoint()
                    if stopping:
                        launch.update(status='interrupted_checkpoint_saved', updates=step)
                        save(HERE/'training_run.json', launch); save(out/'run.json', launch)
                        run.summary.update({'status': launch['status'], 'completed_epochs': epoch})
                        status('interrupted_checkpoint_saved')
                        return
                # Save the completed training epoch before validation, so an
                # interrupted evaluation repeats evaluation, not training data.
                checkpoint()
                status('validation')
                began = time.monotonic()
                metrics = evaluate(model, valid_cache, valid_records, config['evaluation_batch_size'], 'mps',
                    lambda done, total: print(json.dumps({'phase': 'validation', 'epoch': epoch+1, 'clips': done, 'total': total}), flush=True))
                state['active_seconds'] += time.monotonic()-began
                history = {'epoch': epoch+1, 'update': state['update'], 'validation': metrics,
                    'training_window_coordinate_rmse_mm': math.sqrt(state['epoch_sse']/state['epoch_coordinates'])*1000}
                state['history'].append(history)
                log_evaluation(run, 'validation', metrics, state['update'], epoch+1)
                run.log({'update': state['update'], 'epoch': epoch+1,
                         'training/epoch_window_rmse_mm': history['training_window_coordinate_rmse_mm']})
                improved = state['best_validation_rmse_mm'] is None or metrics['coordinate_rmse_mm'] < state['best_validation_rmse_mm']
                if improved:
                    state.update(best_validation_rmse_mm=metrics['coordinate_rmse_mm'], best_epoch=epoch+1)
                state.update(epoch=epoch+1, next_window=0, epoch_sse=0., epoch_coordinates=0)
                if improved:
                    save_checkpoint(out/'best.pt', model, optimizer, state, config, 'mps', identity)
                checkpoint()
                save(out/'history.json', state['history'])
                run.summary.update({'best_validation_rmse_mm': state['best_validation_rmse_mm'],
                                    'best_epoch': state['best_epoch'], 'completed_epochs': epoch+1})
                print(json.dumps({'completed_epoch': epoch+1, 'validation_rmse_mm': metrics['coordinate_rmse_mm'],
                                  'best_epoch': state['best_epoch']}), flush=True)
            if requested_stop:
                checkpoint()
                raise InterruptedError('Stop requested before final test; checkpoint retained')
            # Selection is finished. Only now load the selected model for test.
            best = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(best['model'])
            test_records = read_manifest(manifest, 'test_set')
            test_cache = ClipCache(root, test_records, config['context'], capacity=32)
            status('final_test')
            metrics = evaluate(model, test_cache, test_records, config['evaluation_batch_size'], 'mps',
                lambda done, total: print(json.dumps({'phase': 'final_test', 'clips': done, 'total': total}), flush=True))
            log_evaluation(run, 'test', metrics, state['update'], state['epoch'])
            result = {'run_id': run.id, 'url': run.url, 'status': 'completed', 'config': config,
                'best_epoch': state['best_epoch'], 'best_validation_rmse_mm': state['best_validation_rmse_mm'],
                'test': metrics, 'history': state['history'], 'active_seconds_before_final_test': state['active_seconds'],
                'scope': 'Supplied release split; no unseen-athlete or unseen-action claim.'}
            save(out/'results.json', result)
            save(HERE/'results/full_data_run_1.json', result)
            artifact = wandb.Artifact('e10-full-data-run-1-results', type='model-and-results')
            artifact.add_file(str(out/'best.pt'), name='best.pt')
            artifact.add_file(str(out/'results.json'), name='results.json')
            saved = run.log_artifact(artifact); saved.wait(timeout=90)
            state['completed'] = True
            # Keep latest as the last training weights/state, not the selected
            # earlier weights loaded for final evaluation.
            launch.update(status='completed', results_artifact=saved.qualified_name, updates=state['update'])
            save(HERE/'training_run.json', launch); save(out/'run.json', launch)
            status('completed')
            run.summary.update({'status': 'completed', 'test_coordinate_rmse_mm': metrics['coordinate_rmse_mm']})
            print(json.dumps(launch), flush=True)
        except BaseException as error:
            launch.update(status='failed_or_interrupted', error=f'{type(error).__name__}: {error}')
            save(HERE/'training_run.json', launch); save(out/'run.json', launch)
            run.summary['status'] = launch['status']
            raise


if __name__ == '__main__':
    main()
