"""Complete missing E02 test distributions; reuse frozen E04 test outputs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import evaluate as protocol
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E04, BASE, ROOT = protocol.E04, protocol.BASE, protocol.ROOT
NEW = E04 / 'cache/test_evaluation'
OUT = E04 / 'cache/test_distribution'
read, save, sha = protocol.read, protocol.save, protocol.sha


def status(phase, **values):
    value = {'phase': phase, 'pid': os.getpid(), 'updated_at_unix': time.time(), **values}
    save(OUT / 'status.json', value)
    print(json.dumps(value), flush=True)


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
    completed = read(NEW / 'completion.json'); reference = read(NEW / 'results.json')
    if completed['status'] != 'completed' or read(NEW / 'verification.json')['artifact_state'] != 'COMMITTED':
        raise ValueError('E04 test results are not verified')
    config = read(E04 / 'config.json'); manifest = BASE / 'cache/clip_manifest.json'
    root = BASE / 'cache/full_local'; checkpoint = BASE / 'runs/ba9b8d61/best.pt'
    baseline_result = BASE / 'runs/ba9b8d61/results.json'
    if sha(checkpoint) != config['baseline_checkpoint_sha256']:
        raise ValueError('E02 checkpoint changed')
    if sha(baseline_result) != reference['identity']['baseline_results_sha256']:
        raise ValueError('Original E02 test record changed')
    if sha(manifest) != config['split_manifest_sha256'] or sha(root / 'file_index.json') != config['file_index_sha256']:
        raise ValueError('Data manifest changed')
    if read(root / 'contract.json')['sha256'] != config['prepared_contract_sha256']:
        raise ValueError('Data contract changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved['state']['best_epoch'] != 5:
        raise ValueError('Expected the original selected E02 epoch 5')
    for name, digest in saved['provenance']['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Frozen E02 source changed: ' + name)
    identity = {'E02_checkpoint_sha256': sha(checkpoint), 'E04_test_results_sha256': sha(NEW / 'results.json'),
        'E04_test_identity_sha256': sha(NEW / 'identity.json'), 'manifest_sha256': sha(manifest),
        'E02_original_results_sha256': sha(baseline_result), 'E04_test_identity': reference['identity'],
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), HERE / 'BASELINE_DISTRIBUTION_PLAN.md',
            HERE / 'evaluate.py', E04 / 'evaluate_final.py', E04 / 'occlusion.py', BASE / 'data.py',
            BASE / 'training_ops.py', ROOT / 'src/reconstruction/model.py']}}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (OUT / 'identity.json').exists() and read(OUT / 'identity.json') != identity:
        raise ValueError('Distribution evaluation identity changed')
    save(OUT / 'identity.json', identity)
    e04_identity_hash = hashlib.sha256(json.dumps(reference['identity'], sort_keys=True).encode()).hexdigest()
    records = protocol.read_manifest(manifest, 'test_set')
    cache = protocol.ClipCache(root, records, 27, capacity=32)
    if len(records) != reference['clips']:
        raise ValueError('Test clip coverage changed')
    model = protocol.Reconstructor(**{k: saved['config'][k] for k in ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
    model.load_state_dict(saved['model'], strict=True)
    model.eval().requires_grad_(False).to('mps')
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    import wandb
    prior = read(OUT / 'run.json') if (OUT / 'run.json').exists() else None
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], group='E04',
            id=prior['id'] if prior else uuid.uuid4().hex[:8], resume='allow',
            name='E02 vs E04 — test error distributions', job_type='test-distribution-comparison', dir=str(OUT),
            config={'partition': 'test_set', 'context': 27, 'new_inference': 'E02_only', 'E04_reused': True, 'training': False},
            settings=wandb.Settings(disable_git=True, init_timeout=90)) as run:
        save(OUT / 'run.json', {'id': run.id, 'url': run.url, 'status': 'running'})
        artifact = wandb.Artifact('e04-test-distribution-inputs', type='evaluation-provenance')
        for path in [Path(__file__), HERE / 'BASELINE_DISTRIBUTION_PLAN.md', OUT / 'identity.json']:
            artifact.add_file(str(path), name=path.name)
        artifact = run.log_artifact(artifact); artifact.wait(timeout=90)
        run.use_artifact(completed['artifact'])
        run.use_artifact('nathanteverett/3d-reconstruction/e10-full-data-run-1-results:v0')
        folder = OUT / 'clips'; folder.mkdir(exist_ok=True)
        chunks = {name: [[], []] for name in ['E02', 'E04']}
        actions, vactions = [], []
        frames = resumed = 0; began = time.monotonic()
        for index, record in enumerate(records):
            x, y, valid = cache.load(record['video'])
            input_hash = hashlib.sha256(x.tobytes() + y.tobytes() + valid.tobytes() + str(record['fps']).encode()).hexdigest()
            existing = NEW / 'clips' / f'test_{index:04d}.npz'; meta = read(existing.with_suffix('.json'))
            if meta['input_sha256'] != input_hash or meta['identity_hash'] != e04_identity_hash or meta['output_sha256'] != sha(existing):
                raise ValueError('E04 cached output/input identity mismatch')
            with np.load(existing, allow_pickle=False) as stored:
                new_p, new_v = stored['position_error_mm'], stored['velocity_error_mm_s']
            output = folder / f'test_{index:04d}.npz'; sidecar = output.with_suffix('.json')
            if sidecar.exists():
                row = read(sidecar)
                if row['input_sha256'] != input_hash or row['identity_hash'] != identity_hash or row['output_sha256'] != sha(output):
                    raise ValueError('Invalid E02 result resume')
                with np.load(output, allow_pickle=False) as stored:
                    old_p, old_v = stored['position_error_mm'], stored['velocity_error_mm_s']
                resumed += 1
            else:
                prediction = protocol.predict(model, x, config['evaluation_batch_size'])
                old_p = np.where(valid, np.linalg.norm(prediction-y, axis=-1)*1000, np.nan)
                old_v = np.where(valid[1:] & valid[:-1], np.linalg.norm(np.diff(prediction, axis=0)-np.diff(y, axis=0), axis=-1)*record['fps']*1000, np.nan)
                temporary = output.with_suffix('.partial.npz')
                np.savez_compressed(temporary, prediction=prediction, position_error_mm=old_p, velocity_error_mm_s=old_v)
                temporary.replace(output)
                save(sidecar, {'input_sha256': input_hash, 'identity_hash': identity_hash,
                    'output_sha256': sha(output), 'frames': len(x)})
            if not (np.array_equal(np.isfinite(old_p), valid) and np.array_equal(np.isfinite(new_p), valid)
                    and np.array_equal(np.isfinite(old_v), valid[1:] & valid[:-1])
                    and np.array_equal(np.isfinite(new_v), valid[1:] & valid[:-1])):
                raise ValueError('Error arrays have different coverage')
            for name, p, v in [('E02', old_p, old_v), ('E04', new_p, new_v)]:
                chunks[name][0].append(p); chunks[name][1].append(v)
            actions.extend([record['action']]*len(x)); vactions.extend([record['action']]*(len(x)-1)); frames += len(x)
            if (index+1) % 100 == 0 or index == 0 or index+1 == len(records):
                elapsed = time.monotonic()-began
                status('evaluating_E02', clips=index+1, total=len(records), elapsed_seconds=elapsed,
                       estimated_remaining_seconds=elapsed/(index+1)*(len(records)-index-1))
                run.log({'comparison_progress/clips': index+1})
        arrays = {name: (np.concatenate(parts[0]), np.concatenate(parts[1])) for name, parts in chunks.items()}
        action, va = np.asarray(actions), np.asarray(vactions)
        result = {'status': 'completed', 'clips': len(records), 'frames': frames, 'identity': identity,
            'overall': {name: protocol.pair_metrics(*a) for name, a in arrays.items()},
            'per_joint': {str(j): {name: protocol.pair_metrics(a[0][:, j], a[1][:, j]) for name, a in arrays.items()} for j in range(13)},
            'per_action': {k: {name: protocol.pair_metrics(a[0][action == k], a[1][va == k]) for name, a in arrays.items()} for k in sorted(set(action))},
            'elapsed_seconds': time.monotonic()-began, 'resumed_E02_clips': resumed,
            'E04_inference_repeated': False, 'training_performed': False,
            'definitions': reference['definitions'] | {'comparison': 'Identical original test observations/targets. Frozen E02 inference extends its original report; E04 outputs reused from the completed test.'}}
        old_rmse = result['overall']['E02']['position_mm']['coordinate_rmse']
        expected = reference['E02_previously_recorded_test']['coordinate_rmse_mm']
        if abs(old_rmse-expected) > 1e-6 or frames != reference['frames']:
            raise ValueError('E02 original score or test coverage not reproduced')
        for family, metrics in reference['overall'].items():
            for key, value in metrics.items():
                if abs(result['overall']['E04'][family][key]-value) > 1e-8:
                    raise ValueError('Cached E04 statistics changed')
        if sha(checkpoint) != identity['E02_checkpoint_sha256'] or sha(NEW / 'results.json') != identity['E04_test_results_sha256']:
            raise ValueError('Original checkpoint or results changed')
        result['E02_reproduction_difference_mm'] = abs(old_rmse-expected)
        save(OUT / 'results.json', result)
        table_rows = []
        lines = ['# E02 vs E04 — test error distributions', '', f'{len(records):,} clips / {frames:,} frames; identical original detector inputs. Both checkpoints remain frozen.', '',
            '| Error metric (lower is better) | E02 | E04 | E04 change |', '| --- | ---: | ---: | ---: |']
        for family, unit in [('position_mm', 'mm'), ('velocity_mm_s', 'mm/s')]:
            for key, label in [('coordinate_rmse', 'coordinate RMSE'), ('mean_joint_error', 'mean joint error'), ('joint_error_sd', 'error SD'), ('p95', 'error P95'), ('p99', 'error P99')]:
                old = result['overall']['E02'][family][key]; new = result['overall']['E04'][family][key]
                title = f"{family.split('_')[0].title()} {label} ({unit})"; change = (new/old-1)*100
                lines.append(f'| {title} | {old:.2f} | {new:.2f} | {change:+.2f}% |')
                table_rows.append([title, old, new, change])
        lines += ['', 'SD and percentiles describe Euclidean joint-error magnitudes, not confidence or visible jitter. Velocity errors use adjacent frames and native FPS. Coordinate RMSE averages over x/y/z.', '',
            'E02 reproduces its original test RMSE; E04 results are reused without inference. No model selection, training or new experiment ID. One seed and the supplied-split limitations apply.', '', f'[W&B]({run.url})']
        (OUT / 'REPORT.md').write_text('\n'.join(lines)+'\n')
        run.log({'test_distribution_table': wandb.Table(columns=['metric', 'E02', 'E04', 'change_percent'], data=table_rows)})
        for name, families in result['overall'].items():
            for family, values in families.items():
                for key, value in values.items(): run.summary[f'test/{name}/{family}/{key}'] = value
        artifact = wandb.Artifact('e04-test-distribution-results', type='evaluation-results')
        for name in ['REPORT.md', 'results.json', 'identity.json']:
            artifact.add_file(str(OUT / name), name=name)
        artifact = run.log_artifact(artifact); artifact.wait(timeout=90)
        done = {'id': run.id, 'url': run.url, 'status': 'completed', 'artifact': artifact.qualified_name,
                'training_performed': False, 'E04_inference_repeated': False}
        run.summary.update({'status': 'completed', 'results_artifact': artifact.qualified_name})
        save(OUT / 'completion.json', done); save(OUT / 'run.json', done); status('completed', **done)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('needs_attention', error=f'{type(error).__name__}: {error}')
        raise
