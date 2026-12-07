"""Frozen-checkpoint inference, bounded validation selection and four-condition metrics."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'experiments/E02'
CACHE = HERE/'cache'
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from reconstruction.model import Reconstructor
from data import ClipCache, read_manifest
from training_ops import add_predictions, score_prediction, metrics_from_sums
from filters import four_conditions, CONDITIONS


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status(phase, **values):
    record = {'phase': phase, **values}
    save(CACHE/'status.json', record)
    print(json.dumps(record), flush=True)


@torch.inference_mode()
def predict(model, x, batch_size=32):
    sums = np.zeros(x.shape, dtype=np.float64)
    coverage = np.zeros(len(x), dtype=np.int64)
    count = len(x)-27+1
    if count < 1 or not np.isfinite(x).all():
        raise ValueError('Invalid inference input')
    for offset in range(0, count, batch_size):
        starts = list(range(offset, min(count, offset+batch_size)))
        batch = np.stack([x[s:s+27] for s in starts])
        pred = model(torch.from_numpy(batch).to('mps')).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite model output')
        add_predictions(sums, coverage, starts, pred)
    if np.any(coverage == 0):
        raise ValueError('Uncovered frames')
    return sums/coverage[:, None, None]


def velocity(a, t):
    return np.diff(a, axis=0)/np.diff(t)[:, None, None]


def lag_estimate(pred, target, valid, timestamps):
    """Descriptive 3D velocity alignment; no time shift is applied to reported errors."""
    p, y = velocity(pred, timestamps), velocity(target, timestamps)
    mask = valid[1:] & valid[:-1]
    max_lag = min(int(round(.2/np.median(np.diff(timestamps)))), len(p)//4)
    candidates = []
    for lag in range(-max_lag, max_lag+1):
        if lag > 0:
            pv, yv, m = p[lag:], y[:-lag], mask[lag:] & mask[:-lag]
        elif lag < 0:
            pv, yv, m = p[:lag], y[-lag:], mask[:lag] & mask[-lag:]
        else:
            pv, yv, m = p, y, mask
        a, b = pv[m].ravel(), yv[m].ravel()
        if len(a) < 30 or a.std() < 1e-8 or b.std() < 1e-8:
            continue
        candidates.append((float(np.corrcoef(a, b)[0, 1]), lag))
    if not candidates:
        return {'velocity_alignment_lag_ms': None, 'velocity_alignment_correlation': None}
    correlation, lag = max(candidates)
    return {'velocity_alignment_lag_ms': float(lag*np.median(np.diff(timestamps))*1000),
            'velocity_alignment_correlation': correlation}


def metrics(pred, target, valid, timestamps):
    result = metrics_from_sums(*score_prediction(pred, target, valid))
    error = np.linalg.norm(pred-target, axis=-1)*1000
    pairs = valid[1:] & valid[:-1]
    residual = velocity(pred, timestamps)-velocity(target, timestamps)
    verror = np.linalg.norm(residual, axis=-1)*1000
    result.update(mean_joint_error_mm=float(error[valid].mean()),
        p95_joint_error_mm=float(np.percentile(error[valid], 95)),
        max_joint_error_mm=float(error[valid].max()),
        velocity_coordinate_rmse_mm_s=float(np.sqrt(np.mean(residual[pairs]**2))*1000),
        mean_joint_velocity_error_mm_s=float(verror[pairs].mean()),
        p95_joint_velocity_error_mm_s=float(np.percentile(verror[pairs], 95)),
        valid_joint_pairs=int(pairs.sum()), frames=len(pred))
    result.update(lag_estimate(pred, target, valid, timestamps))
    return result


def candidate_pool(records, selection):
    actions = sorted({r['action'] for r in records})
    pool = []
    for action in actions:
        rows = [r for r in records if r['action'] == action]
        for group in sorted({r['group'] for r in rows})[:selection['groups_per_action']]:
            views = [r for r in rows if r['group'] == group]
            digest = hashlib.sha256(f"{selection['camera_seed']}:{group}".encode()).hexdigest()
            pool.append(views[int(digest[:12], 16) % len(views)])
    return pool


def choose_cases(scored, count):
    hardest = []
    for action in sorted({r['record']['action'] for r in scored}):
        rows = [r for r in scored if r['record']['action'] == action]
        hardest.append(max(rows, key=lambda r: (r['metrics']['p95_joint_error_mm'], r['record']['video'])))
    hardest = sorted(hardest, key=lambda r: -r['metrics']['p95_joint_error_mm'])[:count]
    cases = []
    for i, hard in enumerate(hardest, 1):
        rows = [r for r in scored if r['record']['action'] == hard['record']['action']]
        median = np.median([r['metrics']['p95_joint_error_mm'] for r in rows])
        eligible = [r for r in rows if r['record']['group'] != hard['record']['group']]
        control = min(eligible, key=lambda r: (abs(r['metrics']['p95_joint_error_mm']-median), r['record']['video']))
        cases.extend([{**hard, 'case_id': f'hard_{i:02d}', 'role': 'high_error'},
                      {**control, 'case_id': f'typical_{i:02d}', 'role': 'typical_control'}])
    return cases


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    config = read(HERE/'config.json')
    local_inputs = read(CACHE/'local_inputs.json')
    checkpoint_path = BASE/'runs/ba9b8d61/best.pt'
    if sha(checkpoint_path) != config['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint changed')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    for name, digest in checkpoint['provenance']['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen source changed: '+name)
    if sha(BASE/'cache/clip_manifest.json') != checkpoint['config']['split_manifest_sha256']:
        raise ValueError('Split manifest changed')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac GPU unavailable')
    torch.set_num_threads(4)
    model = Reconstructor(**{k: checkpoint['config'][k] for k in
        ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
    model.load_state_dict(checkpoint['model'])
    model.eval().requires_grad_(False).to('mps')
    personal_path = Path(local_inputs['personal_frontend'])
    personal_manifest = read(personal_path.with_name('frontend_manifest.json'))
    if sha(personal_path) != personal_manifest['cache_sha256']:
        raise ValueError('Personal cached detections changed')
    if sha(local_inputs['personal_source']) != personal_manifest['source_sha256']:
        raise ValueError('Personal footage changed')
    with np.load(personal_path) as f:
        personal_x = f['x'].copy(); personal_t = f['timestamps'].copy()
        personal_size = f['image_size'].copy(); personal_boxes = f['boxes'].copy()

    # Local benchmark before the bounded experiment; do not run the 2D frontend.
    predict(model, personal_x[:59])
    torch.mps.synchronize()
    started = time.perf_counter()
    personal_control = predict(model, personal_x)
    torch.mps.synchronize()
    benchmark_seconds = time.perf_counter()-started
    with np.load(local_inputs['personal_reconstruction']) as previous:
        control_difference = float(np.max(np.abs(personal_control-previous['prediction'])))
    if control_difference > 1e-7:
        raise ValueError('Control no longer reproduces existing personal demo')
    benchmark = {'seconds': benchmark_seconds, 'frames': len(personal_x),
        'fps': len(personal_x)/benchmark_seconds, 'control_max_difference_m': control_difference,
        'scope': 'Warm cached 2D to 3D including overlap averaging; not camera latency or frontend extraction.'}
    save(HERE/'results/benchmark.json', benchmark)
    status('benchmark_complete', **benchmark)

    records = read_manifest(BASE/'cache/clip_manifest.json', 'valid_set')
    cache = ClipCache(BASE/'cache/full_local', records, context=27)
    pool = candidate_pool(records, config['selection'])
    save(CACHE/'candidate_pool.json', pool)
    provenance = {'checkpoint_sha256': sha(checkpoint_path),
        'split_manifest_sha256': sha(BASE/'cache/clip_manifest.json'),
        'data_contract_sha256': sha(BASE/'cache/full_local/contract.json'),
        'personal_cache_sha256': sha(personal_path), 'candidate_pool_sha256': sha(CACHE/'candidate_pool.json'),
        'source_sha256': {p.name: sha(p) for p in HERE.glob('*.py')},
        'config_sha256': sha(HERE/'config.json'), 'plan_sha256': sha(HERE/'PLAN.md'),
        'device': 'Apple M1 MPS', 'torch_version': str(torch.__version__)}
    save(HERE/'results/input_provenance.json', provenance)

    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    import wandb
    run = wandb.init(entity=config['wandb_entity'], project=config['wandb_project'],
        group='E03', name='E03 — 2D Kalman and gate — pilot 1', job_type='inference-ablation',
        config=config, dir=str(HERE), save_code=False)
    save(HERE/'results/run.json', {'run_id': run.id, 'url': run.url, 'status': 'running'})
    artifact = wandb.Artifact('e03-filter-pilot-inputs', type='experiment-plan-source-provenance')
    for path in [HERE/'PLAN.md', HERE/'config.json', HERE/'results/input_provenance.json',
                 HERE/'results/benchmark.json', *sorted(HERE.glob('*.py'))]:
        artifact.add_file(str(path), name=str(path.relative_to(HERE)))
    input_artifact = run.log_artifact(artifact)
    input_artifact.wait(timeout=90)
    run.use_artifact('nathanteverett/3d-reconstruction/e10-full-data-run-1-results:v0')
    run.log({'benchmark/seconds': benchmark_seconds, 'benchmark/fps': benchmark['fps']})

    try:
        scored = []
        (CACHE/'pool').mkdir(exist_ok=True)
        screen_start = time.perf_counter()
        for i, record in enumerate(pool):
            x, y, valid = cache.load(record['video'])
            t = np.arange(len(x))/record['fps']
            pred = predict(model, x)
            score = metrics(pred, y, valid, t)
            entry = {'record': record, 'metrics': score, 'pool_id': i}
            scored.append(entry)
            # Retain all pool predictions locally so selection needs no repeated inference.
            np.savez_compressed(CACHE/f'pool/{i:03d}.npz', prediction=pred)
            if (i+1) % 5 == 0 or i+1 == len(pool):
                status('validation_screen', completed=i+1, total=len(pool))
        save(CACHE/'baseline_screen.json', scored)
        cases = choose_cases(scored, config['selection']['hard_clips'])
        save(CACHE/'selection.json', cases)
        # Freeze selection before any filtered model outputs are observed.
        selection_hash = sha(CACHE/'selection.json')
        result = {'experiment': 'E03', 'run_id': run.id, 'url': run.url,
                  'status': 'evaluating', 'input_artifact': input_artifact.qualified_name,
                  'config': config, 'provenance': provenance, 'selection_sha256': selection_hash,
                  'candidate_pool_clips': len(pool), 'screen_seconds': time.perf_counter()-screen_start,
                  'selection_scope': 'Three high-error clips and three within-action typical controls from a bounded validation pool. Not full-validation or test performance.',
                  'personal_has_3d_reference': False, 'cases': []}
        work = [{'case_id': 'personal', 'role': 'external_development', 'record': None}] + cases
        for case in work:
            case_id = case['case_id']; record = case['record']
            if record is None:
                x, t = personal_x, personal_t
                y = np.full_like(x, np.nan); valid = np.zeros(x.shape[:2], bool)
                baseline = personal_control
                boxes, image_size = personal_boxes, personal_size
            else:
                x, y, valid = cache.load(record['video'])
                t = np.arange(len(x))/record['fps']
                with np.load(CACHE/f"pool/{case['pool_id']:03d}.npz") as f:
                    baseline = f['prediction'].copy()
                with np.load(BASE/'cache/full_local/clips'/Path(record['video']).with_suffix('.npz')) as f:
                    boxes = f['person_boxes'].copy()
                image_size = np.array([0, 0])  # Resolved from verified source video for display.
            start = time.perf_counter()
            inputs, diagnostics = four_conditions(x, t, config['filter'])
            filter_seconds = time.perf_counter()-start
            archive = {'raw_x': x, 'target': y, 'valid': valid, 'timestamps': t,
                       'boxes': boxes, 'image_size': image_size, **diagnostics}
            row = {'case_id': case_id, 'role': case['role'],
                   'action': record['action'] if record else 'personal_lifting',
                   'frames': len(x), 'duration_seconds': float(t[-1]-t[0]),
                   'fps': float(1/np.median(np.diff(t))), 'filter_seconds_all_conditions': filter_seconds,
                   'gate_rejected_fraction': float(diagnostics['rejected'].mean()),
                   'gate_rejected_joint_frames': int(diagnostics['rejected'].sum()),
                   'gate_forced_resets': int(diagnostics['forced_reset'].sum()), 'conditions': {}}
            if record:
                errors = np.where(valid, np.linalg.norm(baseline-y, axis=-1), -np.inf)
                event, joint = np.unravel_index(np.argmax(errors), errors.shape)
                event_mask = abs(t-t[event]) <= .25+1e-9
                row.update(baseline_peak_frame=int(event), baseline_peak_joint=int(joint),
                           baseline_peak_time_seconds=float(t[event]), event_frames=int(event_mask.sum()))
                archive['event_mask'] = event_mask
            for condition in CONDITIONS:
                pred = baseline if condition == 'control' else predict(model, inputs[condition])
                archive['input_'+condition] = inputs[condition]
                archive['prediction_'+condition] = pred
                speed = np.linalg.norm(velocity(pred, t), axis=-1)
                values = {'mean_predicted_speed_m_s': float(speed.mean()),
                          'p95_predicted_speed_m_s': float(np.percentile(speed, 95)),
                          'mean_2d_change_normalized': float(np.linalg.norm(inputs[condition][..., :2]-x[..., :2], axis=-1).mean())}
                if record:
                    values.update(metrics(pred, y, valid, t))
                    values['baseline_event_coordinate_rmse_mm'] = metrics_from_sums(*score_prediction(
                        pred[event_mask], y[event_mask], valid[event_mask]))['coordinate_rmse_mm']
                    values['baseline_peak_joint_error_mm'] = float(np.linalg.norm(pred[event,joint]-y[event,joint])*1000)
                row['conditions'][condition] = values
                run.log({f"{case_id}/{condition}/{k}": v for k, v in values.items()
                         if isinstance(v, (int, float)) and np.isfinite(v)})
            np.savez_compressed(CACHE/f'{case_id}.npz', **archive)
            row['output_sha256'] = sha(CACHE/f'{case_id}.npz')
            result['cases'].append(row)
            status('case_complete', case_id=case_id, rejected=row['gate_rejected_joint_frames'], resets=row['gate_forced_resets'])
        if sha(CACHE/'selection.json') != selection_hash or sha(checkpoint_path) != config['checkpoint_sha256']:
            raise ValueError('Frozen selection or model changed')
        result['status'] = 'evaluation_complete'
        result['weights_changed'] = False
        result['confidence_changed'] = False
        save(HERE/'results/evaluation.json', result)
        table = wandb.Table(columns=['case', 'role', 'action', 'condition', 'position_rmse_mm', 'p95_joint_error_mm', 'velocity_rmse_mm_s', 'peak_event_rmse_mm'])
        for case in result['cases']:
            if case['case_id'] == 'personal':
                continue
            for condition, values in case['conditions'].items():
                table.add_data(case['case_id'], case['role'], case['action'], condition,
                    values['coordinate_rmse_mm'], values['p95_joint_error_mm'], values['velocity_coordinate_rmse_mm_s'],
                    values['baseline_event_coordinate_rmse_mm'])
        run.log({'comparison': table})
        artifact = wandb.Artifact('e03-filter-pilot-results', type='inference-ablation-results')
        artifact.add_file(str(HERE/'results/evaluation.json'))
        saved = run.log_artifact(artifact); saved.wait(timeout=90)
        run.summary.update({'status': 'evaluation_complete_media_pending', 'candidate_pool_clips': len(pool),
            'validation_cases': len(cases), 'weights_changed': False, 'test_used': False,
            'selection_sha256': selection_hash, 'results_artifact': saved.qualified_name})
        save(HERE/'results/run.json', {'run_id': run.id, 'url': run.url, 'status': 'evaluation_complete_media_pending',
                                      'input_artifact': input_artifact.qualified_name, 'results_artifact': saved.qualified_name})
        run.finish()
    except BaseException:
        run.finish(exit_code=1)
        raise


if __name__ == '__main__':
    main()
