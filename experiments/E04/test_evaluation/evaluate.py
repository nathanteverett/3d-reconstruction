"""One frozen E04 test evaluation, resumable without repeating completed clips."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
E04 = HERE.parent
ROOT = E04.parents[1]
BASE = ROOT / 'experiments/E02'
OUT = E04 / 'cache/test_evaluation'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(E04))

import numpy as np
import torch
from data import ClipCache, audit_cache, read_manifest
from evaluate_final import predict, read, save, score, sha
from reconstruction.model import Reconstructor
from training_ops import metrics_from_sums, score_prediction


def status(phase, **values):
    value = {'phase': phase, 'pid': os.getpid(), 'updated_at_unix': time.time(), **values}
    save(OUT / 'status.json', value)
    print(json.dumps(value), flush=True)


def pair_metrics(position, velocity):
    return {'position_mm': score(position), 'velocity_mm_s': score(velocity)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'job.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / 'completion.json').exists():
        print(json.dumps(read(OUT / 'completion.json')))
        return
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Mac GPU required without CPU fallback')
    torch.set_num_threads(4)
    launch = read(E04 / 'training_run.json')
    source = E04 / 'runs' / launch['id']
    config = read(E04 / 'config.json')
    if launch['status'] != 'completed' or read(source / 'wandb_verification.json')['artifact_state'] != 'COMMITTED':
        raise ValueError('Training completion not verified')
    checkpoint = source / 'best.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved['state']['best_epoch'] != 5 or read(source / 'results.json')['best_epoch'] != 5:
        raise ValueError('Expected the already validation-selected epoch 5')
    for relative, digest in saved['provenance']['source_sha256'].items():
        path = ROOT / 'src/reconstruction/model.py' if relative == 'frozen/model.py' else (
            BASE / relative.removeprefix('frozen/') if relative.startswith('frozen/') else E04 / relative)
        if sha(path) != digest:
            raise ValueError('Executed model/training source changed: ' + relative)
    root = BASE / 'cache/full_local'
    manifest = BASE / 'cache/clip_manifest.json'
    if sha(manifest) != config['split_manifest_sha256'] or sha(root / 'file_index.json') != config['file_index_sha256']:
        raise ValueError('Data manifest changed')
    if read(root / 'contract.json')['sha256'] != config['prepared_contract_sha256']:
        raise ValueError('Data contract changed')
    expected_hash = read(source / 'completion_recovery.json')['artifact_files_verified']['best.pt']['sha256']
    if sha(checkpoint) != expected_hash:
        raise ValueError('Selected checkpoint changed')
    records = read_manifest(manifest, 'test_set')
    baseline_path = BASE / 'runs/ba9b8d61/results.json'
    baseline = read(baseline_path)['test']
    if len(records) != 1144 or sum(r['expected_frames_from_metadata'] for r in records) != 279748:
        raise ValueError('Unexpected test coverage')
    identity = {'checkpoint_sha256': sha(checkpoint), 'selected_epoch': 5,
        'config_sha256': sha(E04 / 'config.json'), 'manifest_sha256': sha(manifest),
        'prepared_contract_sha256': config['prepared_contract_sha256'],
        'baseline_results_sha256': sha(baseline_path), 'partition': 'test_set',
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [
            HERE / 'PLAN.md', Path(__file__), E04 / 'evaluate_final.py', E04 / 'occlusion.py',
            BASE / 'data.py', BASE / 'training_ops.py', ROOT / 'src/reconstruction/model.py']}}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (OUT / 'identity.json').exists() and read(OUT / 'identity.json') != identity:
        raise ValueError('Evaluation identity changed; do not silently rerun test')
    save(OUT / 'identity.json', identity)
    status('checking_test_cache')
    cache = ClipCache(root, records, 27, capacity=32)
    audit = audit_cache(cache)
    if not audit['cache_ready'] or audit['frames'] != baseline['frames'] or audit['valid_targets'] * 3 != baseline['valid_coordinates']:
        raise ValueError('Test cache or E02 coverage mismatch')
    save(OUT / 'cache_audit.json', audit)
    model = Reconstructor(**{k: config[k] for k in ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
    model.load_state_dict(saved['model'], strict=True)
    model.eval().requires_grad_(False).to('mps')
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    import wandb
    prior = read(OUT / 'run.json') if (OUT / 'run.json').exists() else None
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], group='E04',
            id=prior['id'] if prior else uuid.uuid4().hex[:8], resume='allow',
            name='E04 — frozen epoch 5 held-out test', job_type='held-out-test', dir=str(OUT),
            config={'checkpoint_epoch': 5, 'partition': 'test_set', 'context': 27,
                    'training': False, 'input_treatment': 'original_cached_detections'},
            settings=wandb.Settings(disable_git=True, init_timeout=90)) as run:
        save(OUT / 'run.json', {'id': run.id, 'url': run.url, 'status': 'running'})
        package = wandb.Artifact('e04-test-evaluation-inputs', type='evaluation-provenance')
        for path in [HERE / 'PLAN.md', Path(__file__), OUT / 'identity.json', OUT / 'cache_audit.json']:
            package.add_file(str(path), name=path.name)
        artifact = run.log_artifact(package); artifact.wait(timeout=90)
        run.use_artifact(launch['results_artifact'])
        run.use_artifact('nathanteverett/3d-reconstruction/e10-full-data-run-1-results:v0')
        folder = OUT / 'clips'; folder.mkdir(exist_ok=True)
        positions, velocities, actions, vactions, groups, vgroups = [], [], [], [], [], []
        total_sse = np.zeros(13); total_count = np.zeros(13, dtype=np.int64)
        began = time.monotonic(); frames = windows = resumed = 0
        for index, record in enumerate(records):
            x, y, valid = cache.load(record['video'])
            input_hash = hashlib.sha256(x.tobytes() + y.tobytes() + valid.tobytes() + str(record['fps']).encode()).hexdigest()
            output = folder / f'test_{index:04d}.npz'; sidecar = output.with_suffix('.json')
            if sidecar.exists():
                row = read(sidecar)
                if row['identity_hash'] != identity_hash or row['input_sha256'] != input_hash or row['output_sha256'] != sha(output):
                    raise ValueError('Invalid cached test result')
                with np.load(output, allow_pickle=False) as stored:
                    prediction = stored['prediction']; p = stored['position_error_mm']; v = stored['velocity_error_mm_s']
                resumed += 1
            else:
                prediction = predict(model, x, config['evaluation_batch_size'])
                p = np.where(valid, np.linalg.norm(prediction - y, axis=-1) * 1000, np.nan)
                pairs = valid[1:] & valid[:-1]
                v = np.where(pairs, np.linalg.norm(np.diff(prediction, axis=0) - np.diff(y, axis=0), axis=-1) * record['fps'] * 1000, np.nan)
                temporary = output.with_suffix('.partial.npz')
                np.savez_compressed(temporary, prediction=prediction, position_error_mm=p, velocity_error_mm_s=v)
                temporary.replace(output)
                save(sidecar, {'identity_hash': identity_hash, 'input_sha256': input_hash,
                    'output_sha256': sha(output), 'frames': len(x), 'metrics': pair_metrics(p, v)})
            if not np.array_equal(np.isfinite(p), valid) or not np.array_equal(np.isfinite(v), valid[1:] & valid[:-1]):
                raise ValueError('Metric coverage differs from target validity')
            sse, count = score_prediction(prediction, y, valid)
            total_sse += sse; total_count += count
            positions.append(p); velocities.append(v)
            group = hashlib.sha256(record['group'].encode()).hexdigest()[:12]
            actions.extend([record['action']] * len(x)); vactions.extend([record['action']] * (len(x)-1))
            groups.extend([group] * len(x)); vgroups.extend([group] * (len(x)-1))
            frames += len(x); windows += len(x)-26
            if (index+1) % 100 == 0 or index == 0 or index+1 == len(records):
                elapsed = time.monotonic()-began
                status('evaluating_test', clips=index+1, total=len(records), frames=frames,
                       elapsed_seconds=elapsed, estimated_remaining_seconds=elapsed/(index+1)*(len(records)-index-1))
                run.log({'test_progress/clips': index+1})
        p = np.concatenate(positions); v = np.concatenate(velocities)
        action, va = np.asarray(actions), np.asarray(vactions)
        group, vg = np.asarray(groups), np.asarray(vgroups)
        result = {'status': 'completed', 'clips': len(records), 'frames': frames, 'windows': windows,
            'overall': pair_metrics(p, v), 'position_protocol': metrics_from_sums(total_sse, total_count),
            'per_action': {a: pair_metrics(p[action == a], v[va == a]) for a in sorted(set(action))},
            'per_joint': {str(j): pair_metrics(p[:, j], v[:, j]) for j in range(13)},
            'per_recording_group': {g: pair_metrics(p[group == g], v[vg == g]) for g in sorted(set(group))},
            'E02_previously_recorded_test': baseline, 'identity': identity,
            'elapsed_evaluation_seconds': time.monotonic()-began, 'resumed_clips': resumed,
            'scope': 'One frozen validation-selected E04 checkpoint; original supplied test split. No training or test selection.',
            'definitions': {'position': 'Root-relative camera coordinates. Coordinate RMSE divides squared Euclidean joint error by three.',
                'velocity': 'Adjacent-frame prediction-minus-target displacement times native FPS; only valid endpoints within the same clip.',
                'tails': 'Population SD and percentiles of Euclidean error magnitudes, not motion variability.',
                'comparison': 'E02 position metrics are reused from its recorded test. No E02 test velocity/tail values are available here.'}}
        if (frames, windows, int(total_count.sum())) != (baseline['frames'], baseline['windows'], baseline['valid_coordinates']):
            raise ValueError('Test coverage differs from baseline')
        if abs(result['position_protocol']['coordinate_rmse_mm'] - result['overall']['position_mm']['coordinate_rmse']) > 1e-8:
            raise ValueError('Independent coordinate/Euclidean metric cross-check failed')
        if sha(checkpoint) != identity['checkpoint_sha256'] or sha(manifest) != identity['manifest_sha256']:
            raise ValueError('Checkpoint or manifest changed during evaluation')
        save(OUT / 'results.json', result)
        actual = result['overall']['position_mm']['coordinate_rmse']; old = baseline['coordinate_rmse_mm']
        lines = ['# E04 — held-out test', '', f'All {len(records):,} clips / {frames:,} frames. Frozen validation-selected epoch 5; original cached inputs.', '',
            '| Test position coordinate RMSE | E02 (previously recorded) | E04 |', '| --- | ---: | ---: |',
            f'| mm | {old:.2f} | {actual:.2f} |', '', f'E04 minus E02: {actual-old:+.2f} mm ({(actual/old-1)*100:+.2f}%).', '',
            '| E04 error statistic | Position (mm) | Velocity (mm/s) |', '| --- | ---: | ---: |']
        for key in ['coordinate_rmse', 'mean_joint_error', 'joint_error_sd', 'p95', 'p99']:
            lines.append(f"| {key.replace('_', ' ')} | {result['overall']['position_mm'][key]:.2f} | {result['overall']['velocity_mm_s'][key]:.2f} |")
        lines += ['', 'E02 test velocity/tail metrics were not recorded in the original test evaluation; its validation values are not test comparators.', '',
            'One seed and the supplied split; no unseen-athlete claim. Test results do not change the evaluated checkpoint or configuration.', '', f'[W&B]({run.url})']
        (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
        for family, values in result['overall'].items():
            for key, value in values.items(): run.summary[f'test/{family}/{key}'] = value
        run.log({'test_by_action': wandb.Table(columns=['action', 'E02_position_rmse_mm', 'E04_position_rmse_mm'],
            data=[[a, baseline['per_action'][a]['coordinate_rmse_mm'], m['position_mm']['coordinate_rmse']] for a, m in result['per_action'].items()])})
        artifact = wandb.Artifact('e04-held-out-test-results', type='evaluation-results')
        for name in ['results.json', 'REPORT.md', 'identity.json', 'cache_audit.json']:
            artifact.add_file(str(OUT / name), name=name)
        artifact = run.log_artifact(artifact); artifact.wait(timeout=90)
        done = {'id': run.id, 'url': run.url, 'status': 'completed', 'artifact': artifact.qualified_name,
                'checkpoint_epoch': 5, 'coordinate_rmse_mm': actual, 'training_performed': False}
        run.summary.update({'status': 'completed', 'results_artifact': artifact.qualified_name, 'test_used': True})
        save(OUT / 'completion.json', done); save(OUT / 'run.json', done)
        status('completed', **done)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('needs_attention', error=f'{type(error).__name__}: {error}')
        raise
