"""Five-epoch continuation of completed E08, preserving model, optimizer and data."""
import argparse
import base64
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
EXPERIMENT = "E09"
ROOT = next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
BASE = ROOT/'experiments/E02'
CONTROL = ROOT/'experiments/E08'
AUGMENTATION_SOURCE = ROOT/'experiments/E04'
sys.path.append(str(AUGMENTATION_SOURCE))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT/'src'))
from reconstruction.model import position_mse
from alternating_model import AlternatingReconstructor
from checkpointing import save_checkpoint, restore_checkpoint
from data import ClipCache, EpochWindows, audit_cache, read_manifest
from epoch_evaluation import evaluate
from losses import velocity_mse, acceleration_penalty
from inputs import OcclusionCache, training_batch
from evaluate_final import final_comparison
from protocol import records_for, baseline_checkpoint
from continuation import restore_parent, continuation_rate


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
    return AlternatingReconstructor(**{k: config[k] for k in ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']}).to('mps')


def new_optimizer(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])


def update(model, optimizer, batch, config):
    x, y, valid, fps = (torch.from_numpy(a).to('mps') for a in batch)
    optimizer.zero_grad(set_to_none=True)
    pred = model(x)
    position = position_mse(pred, y, valid)
    velocity, pairs = velocity_mse(pred, y, valid, fps)
    acceleration, triples = acceleration_penalty(pred, valid, fps)
    total = position + config['velocity_weight']*velocity + config['acceleration_weight']*acceleration
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite training objective')
    total.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step()
    return float(position.detach()), float(gradient), int(valid.sum())*3, float(velocity.detach()), pairs, float(acceleration.detach()), triples


def make_batch(cache, windows, indices, epoch, config):
    selections = windows.selections(indices)
    batch, events = training_batch(cache, cache.occlusions, selections, indices, epoch, config['augmentation'])
    fps = np.asarray([cache.records[video]['fps'] for video,_ in selections], dtype=np.float32)
    return (*batch, fps), events


def benchmark(config, cache, records, windows, measured_updates=20):
    model = new_model(config)
    optimizer = new_optimizer(model, config)
    restore_parent(model, optimizer, config, 'mps')
    order = windows.order(config['parent_epochs'])
    times, memory = [], []
    if not 20 <= measured_updates <= 500:
        raise ValueError('Benchmark length must be between 20 and 500 timed updates')
    for index in range(5+measured_updates):
        indices = order[index*config['batch_size']:(index+1)*config['batch_size']]
        torch.mps.synchronize()
        start = time.perf_counter()
        for group in optimizer.param_groups:
            group['lr'] = continuation_rate(config['parent_updates']+index+1, config)
        update(model, optimizer, make_batch(cache, windows, indices, config['parent_epochs'], config)[0], config)
        torch.mps.synchronize()
        if index >= 5:
            times.append(time.perf_counter()-start)
        memory.append(torch.mps.driver_allocated_memory())
    # Includes CPU accumulation and metric calculations on three representative
    # training clips. It does not consume validation or test prediction errors.
    # Deterministic training-only timing sample, one view per distinct action.
    pilot = []
    for record in records:
        if not any(p['action'] == record['action'] for p in pilot):
            pilot.append(record)
        if len(pilot) == 3: break
    begin = time.perf_counter()
    result = evaluate(model, cache, pilot, config['evaluation_batch_size'], 'mps', thresholds=config['diagnostic_thresholds'])
    torch.mps.synchronize()
    evaluation_seconds = time.perf_counter()-begin
    per_window = evaluation_seconds/result['windows']
    training_seconds = float(np.mean(times))*config['continuation_updates']
    validation_seconds = per_window*config['expected_validation_windows']
    baseline_validation_seconds = read(CONTROL/'results/mac_training_batch32.json')['validation_minutes_per_epoch']*60
    comparison_seconds = 3*validation_seconds + 3*baseline_validation_seconds
    total = training_seconds+config['additional_epochs']*validation_seconds+comparison_seconds
    measured = {'hardware': platform.platform(), 'device': 'mps', 'torch_version': torch.__version__,
        'batch_size': config['batch_size'], 'training_windows': len(windows),
        'updates_per_epoch': math.ceil(len(windows)/config['batch_size']),
        'timed_updates': len(times), 'mean_step_seconds': float(np.mean(times)),
        'windows_per_second': config['batch_size']/float(np.mean(times)),
        'training_minutes_per_epoch': training_seconds/config['additional_epochs']/60,
        'validation_minutes_per_epoch': validation_seconds/60,
        'paired_validation_minutes': comparison_seconds/60,
        'projected_total_hours_including_paired_validation': total/3600,
        'projected_total_hours_with_20_percent_margin': total*1.2/3600,
        'sampled_driver_memory_MB': max(memory)/1e6,
        'recommended_GPU_working_set_GiB': torch.mps.recommended_max_memory()/2**30,
        'resident_training_arrays_MB': sum(sum(a.nbytes for a in arrays) for arrays in cache.memory.values())/1e6,
        'weights_discarded': True, 'training_started': False, 'comparison_conditions': 6,
        'baseline_validation_minutes_per_condition':baseline_validation_seconds/60,
        'limitations': ['Short timing; sustained thermal load and other apps can change throughput.',
                       'Memory sampled after updates, not a measured within-update peak.',
                       'Evaluation extrapolated from three training views; includes stitching and metrics.']}
    del model, optimizer
    torch.mps.empty_cache()
    return measured


def resolve_control_source(name):
    if name == 'frozen/model.py':
        return ROOT/'src/reconstruction/model.py'
    return ROOT/'experiments'/name[7:] if name.startswith('frozen/') else CONTROL/name


def source_paths():
    local = ['train.py','losses.py','diagnostics.py','epoch_evaluation.py','evaluate_final.py',
        'alternating_model.py','verify.py','PLAN.md','test_velocity.py','test_acceleration.py',
        'test_attention.py','protocol.py','prepare.py','test_context.py','continuation.py','test_continuation.py']
    paths = {name: HERE/name for name in local}
    old = baseline_checkpoint(read(HERE/'config.json'))
    for name in old['provenance']['source_sha256']:
        label = name if name.startswith('frozen/') else 'frozen/E08/'+name
        paths[label] = resolve_control_source(name)
    paths['frozen/E08/config.json'] = CONTROL/'config.json'
    return paths


def provenance(config):
    old = baseline_checkpoint(config)
    if read(CONTROL/'config.json') != old['config']:
        raise ValueError('E08 configuration changed')
    for name,digest in old['provenance']['source_sha256'].items():
        if sha(resolve_control_source(name)) != digest:
            raise ValueError('Frozen E08 source changed: '+name)
    return {'source_sha256': {name:sha(path) for name,path in source_paths().items()},
        'prepared_contract_sha256': config['prepared_contract_sha256'],
        'file_index_sha256': config['file_index_sha256'],
        'split_manifest_sha256': sha(BASE/'cache/clip_manifest.json'),
        'calibration_sha256':sha(HERE/'results/calibration.json'),
        'reference_audit_sha256':sha(HERE/'results/reference_audit.json'),
        'coverage_sha256':sha(HERE/'results/coverage.json'),
        'baseline_reference_sha256':sha(HERE/'results/baseline_reference.json'),
        'parent_checkpoint_sha256':config['baseline_checkpoint_sha256'],
        'occlusion_contract_sha256':read(AUGMENTATION_SOURCE/'cache/contract.json')['sha256']}


def snapshot(run, config, identity, out):
    import wandb
    package=wandb.Artifact(EXPERIMENT.lower()+'-cosine-continuation-inputs',type='training-plan-source-and-data-provenance')
    paths=source_paths()
    paths['config.json']=HERE/'config.json'
    for name in ['mac_training_batch32.json','calibration.json','reference_audit.json','integration_verification.json','cache_audit.json','occlusion_cache_audit.json','coverage.json','baseline_reference.json']:
        paths['results/'+name]=HERE/'results'/name
    for label,path in paths.items():
        destination=out/'source_snapshot'/label;destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(path.read_bytes());package.add_file(str(destination),name=label)
    save(out/'data_provenance.json',identity);package.add_file(str(out/'data_provenance.json'),name='data_provenance.json')
    saved=run.log_artifact(package);saved.wait(timeout=90)
    run.use_artifact('nathanteverett/3d-reconstruction/e08-context-results:v0')
    run.use_artifact('nathanteverett/3d-reconstruction/e09-continuation-inputs:v0')
    run.use_artifact('nathanteverett/3d-reconstruction/e04-image-occlusion-inputs:v0')
    return saved.qualified_name


def log_evaluation(run, prefix, metrics, step, epoch):
    values = {f'{prefix}/coordinate_rmse_mm': metrics['coordinate_rmse_mm'],
        f'{prefix}/mean_action_rmse_mm': metrics['mean_action_rmse_mm'],
        f'{prefix}/mean_recording_group_rmse_mm': metrics['mean_recording_group_rmse_mm'],
        'update': step, 'epoch': epoch}
    values.update({f'{prefix}/action/{name}/rmse_mm': value['coordinate_rmse_mm']
                   for name, value in metrics['per_action'].items()})
    for family, stats in metrics['temporal'].items():
        if isinstance(stats,dict):
            for name,value in stats.items():
                if isinstance(value,(float,int)):
                    values[f'{prefix}/{family}/{name}']=value
    run.log(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-only', action='store_true')
    parser.add_argument('--benchmark-updates', type=int, default=20)
    parser.add_argument('--resume-run')
    args = parser.parse_args()
    config = read(HERE/'config.json')
    if config['attention'] != 'factorized_alternating' or config['block_layout'] != ['spatial','temporal','spatial','temporal']:
        raise ValueError('Only the agreed four-block S-T-S-T architecture is authorized')
    if config['augmentation']['kind'] != 'cached_actual_pose_after_image_occlusion':
        raise ValueError('Only actual image-occlusion detector outputs are authorized')
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Mac GPU is required; CPU fallback is disabled')
    torch.set_num_threads(4)
    manifest = BASE/'cache/clip_manifest.json'
    root = BASE/'cache/full_local'
    if sha(manifest) != config['split_manifest_sha256']:
        raise ValueError('Split manifest changed')
    if read(root/'contract.json')['sha256'] != config['prepared_contract_sha256'] or sha(root/'file_index.json') != config['file_index_sha256']:
        raise ValueError('Prepared data version changed')
    if not read(BASE/'results/source_overlap_content_review.json')['label_content_screen_passed']:
        raise ValueError('Source overlap review requires attention')
    records = records_for(config, 'train_set')
    cache = ClipCache(root, records, config['context'], capacity=len(records))
    audit = audit_cache(cache)
    if not audit['cache_ready']:
        raise ValueError(f'Training inputs failed verification: {audit}')
    save(HERE/'results/cache_audit.json', audit)
    cache.occlusions = OcclusionCache(AUGMENTATION_SOURCE/'cache', records, root)
    for record in records:
        cache.occlusions.load(record['video'])
    windows = EpochWindows(records, config['context'], config['seed'])
    updates_per_epoch = math.ceil(len(windows)/config['batch_size'])
    if len(windows) != config['expected_training_windows'] or updates_per_epoch*config['epochs'] != config['total_updates']:
        raise ValueError('Epoch length differs from planned update budget')
    identity = provenance(config)
    if args.benchmark_only:
        measured = benchmark(config, cache, records, windows, args.benchmark_updates)
        measured['provenance'] = identity
        measured['config_sha256'] = sha(HERE/'config.json')
        save(HERE/'results/mac_training_batch32.json', measured)
        print(json.dumps(measured, indent=2), flush=True)
        return
    preparation = read(AUGMENTATION_SOURCE/'results/preparation.json')
    if preparation['status'] != 'ready' or preparation['clips'] != 4010:
        raise ValueError('Full train/validation occlusion preparation is incomplete')
    measured = read(HERE/'results/mac_training_batch32.json')
    if measured['provenance'] != identity or measured['config_sha256'] != sha(HERE/'config.json'):
        raise ValueError('Benchmark does not match this training implementation/configuration')
    if measured['projected_total_hours_with_20_percent_margin'] > config['local_runtime_limit_hours']:
        raise RuntimeError('Measured run exceeds local runtime preference; discuss before starting')
    if not (EXPERIMENT.startswith('E') and EXPERIMENT[1:].isdigit()):
        raise ValueError('Assign the experiment ID at launch before starting training')
    valid_records = records_for(config, 'valid_set')
    valid_cache = ClipCache(root, valid_records, config['context'], capacity=len(valid_records))
    valid_cache.occlusions = OcclusionCache(AUGMENTATION_SOURCE/'cache', valid_records, root)
    for record in valid_records:
        valid_cache.occlusions.load(record['video'])
    save(HERE/'results/occlusion_cache_audit.json', {'train_clips':len(cache.occlusions.memory),
        'validation_clips':len(valid_cache.occlusions.memory), 'test_used':False,
        'contract_sha256':cache.occlusions.contract, 'hashes_verified':True})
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
    if args.resume_run and (out/'results.json').exists() and read(out/'results.json')['status'] == 'completed':
        raise ValueError('This run has already completed; do not repeat final testing')
    out.mkdir(parents=True, exist_ok=True)
    model = new_model(config)
    optimizer = new_optimizer(model, config)
    state = {'epoch': 0, 'next_window': 0, 'update': 0, 'active_seconds': 0.,
             'best_validation_rmse_mm': None, 'best_epoch': None, 'history': [],
             'epoch_sse': 0., 'epoch_coordinates': 0, 'epoch_velocity_sse':0., 'epoch_velocity_coordinates':0, 'epoch_acceleration_sse':0., 'epoch_acceleration_coordinates':0, 'input_artifact': None,
             'seen_windows': 0, 'augmented_windows': 0, 'selected_windows': 0, 'changed_frames': 0}
    if args.resume_run:
        state = restore_checkpoint(out/'latest.pt', model, optimizer, config, 'mps', identity)
        if state.get('completed'):
            raise ValueError('This run has already completed')
    else:
        state = restore_parent(model, optimizer, config, 'mps')
        (out/'best.pt').write_bytes((CONTROL/'runs'/config['baseline_run']/'best.pt').read_bytes())
        save(out/'history.json', state['history'])
    requested_stop = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda sig, frame: requested_stop.append(sig))
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], group=EXPERIMENT,
        id=run_id, resume='must' if args.resume_run else 'never', job_type='full-data-training',
        name=EXPERIMENT+' — E08 continuation, fresh cosine cycle, epochs 6–10', dir=str(HERE), config={**config,'experiment':EXPERIMENT},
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
                 'best_validation_rmse_mm': state['best_validation_rmse_mm'],
                 'seen_windows':state['seen_windows'], 'augmented_windows':state['augmented_windows']})

        def checkpoint():
            save_checkpoint(out/'latest.pt', model, optimizer, state, config, 'mps', identity)

        try:
            for epoch in range(state['epoch'], config['epochs']):
                order = windows.order(epoch)
                model.train()
                for offset in range(state['next_window'], len(windows), config['batch_size']):
                    began = time.monotonic()
                    step = state['update']+1
                    rate = continuation_rate(step, config)
                    for group in optimizer.param_groups:
                        group['lr'] = rate
                    indices = order[offset:offset+config['batch_size']]
                    batch, events = make_batch(cache, windows, indices, epoch, config)
                    loss, gradient, coordinates, velocity, velocity_coordinates, acceleration, acceleration_coordinates = update(model, optimizer, batch, config)
                    state['seen_windows'] += len(indices)
                    state['augmented_windows'] += sum(e['frames'] > 0 for e in events)
                    state['selected_windows'] += sum(e['selected'] for e in events)
                    state['changed_frames'] += sum(e['frames'] for e in events)
                    state['active_seconds'] += time.monotonic()-began
                    state.update(update=step, next_window=offset+len(indices))
                    state['epoch_sse'] += loss*coordinates
                    state['epoch_coordinates'] += coordinates
                    state['epoch_velocity_sse'] += velocity*velocity_coordinates
                    state['epoch_velocity_coordinates'] += velocity_coordinates
                    state['epoch_acceleration_sse'] += acceleration*acceleration_coordinates
                    state['epoch_acceleration_coordinates'] += acceleration_coordinates
                    if step % 100 == 0 or offset == 0 or state['next_window'] == len(windows):
                        record = {'update': step, 'epoch': epoch+state['next_window']/len(windows),
                            'training/position_mse_m2': loss, 'training/velocity_mse_m2_s2': velocity,
                            'training/acceleration_penalty_m2_s4':acceleration,
                            'training/total_objective_m2':loss+config['velocity_weight']*velocity+config['acceleration_weight']*acceleration,
                            'training/weighted_acceleration_to_base_ratio':config['acceleration_weight']*acceleration/max(loss+config['velocity_weight']*velocity,1e-12),
                            'training/weighted_velocity_to_position_ratio':config['velocity_weight']*velocity/max(loss,1e-12), 'training/batch_rmse_mm': math.sqrt(loss)*1000,
                            'training/learning_rate': rate, 'training/gradient_norm_before_clip': gradient,
                            'training/active_seconds': state['active_seconds'],
                            'training/augmented_window_fraction':state['augmented_windows']/state['seen_windows'],
                            'training/synthetic_variant_selection_fraction':state['selected_windows']/state['seen_windows'],
                            'training/changed_frame_fraction':state['changed_frames']/(config['context']*state['seen_windows'])}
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
                    lambda done, total: print(json.dumps({'phase': 'validation', 'epoch': epoch+1, 'clips': done, 'total': total}), flush=True), thresholds=config['diagnostic_thresholds'])
                state['active_seconds'] += time.monotonic()-began
                history = {'epoch': epoch+1, 'update': state['update'], 'validation': metrics,
                    'training_window_coordinate_rmse_mm': math.sqrt(state['epoch_sse']/state['epoch_coordinates'])*1000,
                    'training_window_velocity_rmse_mm_s':math.sqrt(state['epoch_velocity_sse']/state['epoch_velocity_coordinates'])*1000,
                    'training_window_predicted_acceleration_rms_mm_s2':math.sqrt(state['epoch_acceleration_sse']/state['epoch_acceleration_coordinates'])*1000}
                state['history'].append(history)
                log_evaluation(run, 'validation', metrics, state['update'], epoch+1)
                run.log({'update': state['update'], 'epoch': epoch+1,
                         'training/epoch_window_rmse_mm': history['training_window_coordinate_rmse_mm']})
                improved = state['best_validation_rmse_mm'] is None or metrics['coordinate_rmse_mm'] < state['best_validation_rmse_mm']
                if improved:
                    state.update(best_validation_rmse_mm=metrics['coordinate_rmse_mm'], best_epoch=epoch+1)
                state.update(epoch=epoch+1, next_window=0, epoch_sse=0., epoch_coordinates=0, epoch_velocity_sse=0., epoch_velocity_coordinates=0, epoch_acceleration_sse=0., epoch_acceleration_coordinates=0)
                if improved:
                    save_checkpoint(out/'best.pt', model, optimizer, state, config, 'mps', identity)
                save_checkpoint(out/f'epoch_{epoch+1}.pt', model, optimizer, state, config, 'mps', identity)
                checkpoint()
                save(out/'history.json', state['history'])
                run.summary.update({'best_validation_rmse_mm': state['best_validation_rmse_mm'],
                                    'best_epoch': state['best_epoch'], 'completed_epochs': epoch+1})
                print(json.dumps({'completed_epoch': epoch+1, 'validation_rmse_mm': metrics['coordinate_rmse_mm'],
                                  'best_epoch': state['best_epoch']}), flush=True)
            if requested_stop:
                checkpoint()
                raise InterruptedError('Stop requested before final validation comparison')
            best=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(best['model'])
            status('final_validation_comparison')
            comparison=final_comparison(model,valid_cache,valid_records,config,out,run)
            if provenance(config) != identity:
                raise ValueError('Frozen implementation or dataset identity changed during training')
            result={'run_id':run.id,'url':run.url,'status':'completed','config':config,
                'best_epoch':state['best_epoch'],'best_validation_rmse_mm':state['best_validation_rmse_mm'],
                'history':state['history'],'active_training_validation_seconds':state['active_seconds'],
                'seen_windows':state['seen_windows'],'augmented_windows':state['augmented_windows'],
                'selected_windows':state['selected_windows'],'changed_frames':state['changed_frames'],'comparison':comparison,
                'scope':'Supplied release validation only; no unseen-athlete claim; no test-set evaluation.'}
            save(out/'results.json',result);save(HERE/'results/training_result.json',result)
            artifact=wandb.Artifact(EXPERIMENT.lower()+'-cosine-continuation-results',type='model-and-results',
                metadata={'run_id':run.id,'best_checkpoint_sha256':sha(out/'best.pt')})
            for path,label in [(out/'best.pt','best.pt'),(out/'results.json','results.json'),
                (out/'comparison.json','comparison.json'),
                (out/'REPORT.md','REPORT.md'),(out/'comparison_verification.json','comparison_verification.json')]:
                artifact.add_file(str(path),name=label)
            for epoch_path in sorted(out.glob('epoch_*.pt')):
                artifact.add_file(str(epoch_path),name=epoch_path.name)
            saved=run.log_artifact(artifact)
            artifact_name=None
            try:
                saved.wait(timeout=300)
                artifact_name=saved.qualified_name
            except Exception as error:
                save(out/'upload_wait_issue.json',{'computation_completed':True,'error':str(error),
                    'note':'Do not repeat training/evaluation. Verify committed result files separately.'})
            launch.update(status='completed' if artifact_name else 'completed_upload_pending',
                results_artifact=artifact_name,updates=state['update'])
            save(HERE/'training_run.json',launch);save(out/'run.json',launch)
            status(launch['status'])
            run.summary.update({'status':launch['status'],'results_artifact':artifact_name,
                'test_used':False,'cloud_spend_usd':0,'best_validation_rmse_mm':state['best_validation_rmse_mm']})
            print(json.dumps(launch),flush=True)
        except BaseException as error:
            launch.update(status='failed_or_interrupted', error=f'{type(error).__name__}: {error}')
            save(HERE/'training_run.json', launch); save(out/'run.json', launch)
            run.summary['status'] = launch['status']
            raise
    # Verify artifact identity/content even if the SDK wait timed out. A finished
    # computation is not a failed training run merely because sync is pending.
    try:
        api=wandb.Api(timeout=45);remote=api.run(config['wandb_entity']+'/'+config['wandb_project']+'/'+run_id)
        matches=[a for a in remote.logged_artifacts() if a.type=='model-and-results' and a.metadata.get('run_id')==run_id]
        if len(matches)!=1:raise ValueError('Result artifact not yet uniquely available')
        artifact=matches[0]
        if str(artifact.state)!='COMMITTED':raise ValueError('Result artifact still pending')
        expected={'best.pt','results.json','comparison.json','REPORT.md','comparison_verification.json',
                  *[f'epoch_{i}.pt' for i in range(config['parent_epochs']+1,config['epochs']+1)]}
        if set(artifact.manifest.entries)!=expected:raise ValueError('Incomplete result artifact')
        for name,entry in artifact.manifest.entries.items():
            digest=base64.b64encode(hashlib.md5((out/name).read_bytes()).digest()).decode()
            if digest!=entry.digest:raise ValueError('Artifact digest mismatch: '+name)
        launch.update(status='completed',results_artifact=artifact.qualified_name)
        save(HERE/'training_run.json',launch);save(out/'run.json',launch);status('completed')
        remote.summary['status']='completed';remote.summary['results_artifact']=artifact.qualified_name
        remote.summary['verified_result_files']=len(expected);remote.summary.update()
        save(out/'wandb_verification.json',{'state':remote.state,'artifact':artifact.qualified_name,
             'artifact_state':str(artifact.state),'file_digests_match':True,'files_verified':len(expected),
             'computation_completed':True,'summary_may_be_eventually_consistent':True})
    except Exception as error:
        save(out/'wandb_verification.json',{'status':'verification_pending','error':str(error),'training_completed':True})


if __name__ == '__main__':
    main()
