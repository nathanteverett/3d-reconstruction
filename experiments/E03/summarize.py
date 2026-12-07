"""Aggregate already-computed E03 results and verify the frozen comparison."""
from pathlib import Path
import numpy as np
from evaluate import HERE, BASE, CACHE, read, save, sha
from filters import CONDITIONS


def main():
    result = read(HERE/'results/evaluation.json')
    cases = [c for c in result['cases'] if c['case_id'] != 'personal']
    summary = {'scope': 'Six deliberately selected validation clips, 1326 frames; not a full-validation result.',
               'validation_clips': len(cases), 'frames': sum(c['frames'] for c in cases),
               'conditions': {}}
    errors = {n: [] for n in CONDITIONS}
    checked = []
    for case in result['cases']:
        path = CACHE/f"{case['case_id']}.npz"
        if sha(path) != case['output_sha256']:
            raise ValueError('Output hash changed')
        with np.load(path) as d:
            for name in CONDITIONS:
                np.testing.assert_array_equal(d['input_'+name][...,2], d['raw_x'][...,2])
                if not np.isfinite(d['prediction_'+name]).all():
                    raise ValueError('Nonfinite output')
                if case['case_id'] != 'personal':
                    errors[name].append(np.linalg.norm(d['prediction_'+name]-d['target'],axis=-1)[d['valid']]*1000)
            np.testing.assert_array_equal(d['input_control'],d['raw_x'])
            accepted = ~d['rejected']
            np.testing.assert_array_equal(d['input_gate'][accepted],d['raw_x'][accepted])
            if case['case_id'] == 'personal':
                previous = read(CACHE/'local_inputs.json')['personal_reconstruction']
                with np.load(previous) as old:
                    np.testing.assert_array_equal(d['prediction_control'],old['prediction'])
        checked.append(case['case_id'])
    for name in CONDITIONS:
        values = [c['conditions'][name] for c in cases]
        total_coordinates = sum(v['valid_coordinates'] for v in values)
        total_pairs = sum(v['valid_joint_pairs'] for v in values)
        joint_errors = np.concatenate(errors[name])
        summary['conditions'][name] = {
            'coordinate_rmse_mm': float(np.sqrt(sum(v['coordinate_rmse_mm']**2*v['valid_coordinates'] for v in values)/total_coordinates)),
            'velocity_coordinate_rmse_mm_s': float(np.sqrt(sum(v['velocity_coordinate_rmse_mm_s']**2*v['valid_joint_pairs'] for v in values)/total_pairs)),
            'mean_joint_error_mm': float(joint_errors.mean()),
            'p95_joint_error_mm': float(np.percentile(joint_errors,95)),
            'clips_with_lower_position_rmse': sum(v['coordinate_rmse_mm']<c['conditions']['control']['coordinate_rmse_mm'] for v,c in zip(values,cases)),
            'valid_coordinates': total_coordinates, 'valid_joint_pairs': total_pairs}
    config = result['config']
    if sha(BASE/'runs/ba9b8d61/best.pt') != config['checkpoint_sha256']:
        raise ValueError('E02 checkpoint changed')
    if sha(HERE/'config.json') != result['provenance']['config_sha256']:
        raise ValueError('Experiment settings changed')
    for name,digest in result['provenance']['source_sha256'].items():
        if sha(HERE/name) != digest:
            raise ValueError('Executed source changed: '+name)
    selection = read(CACHE/'selection.json')
    if sha(CACHE/'selection.json') != result['selection_sha256']:
        raise ValueError('Case selection changed')
    if any(c['record']['partition'] != 'valid_set' for c in selection):
        raise ValueError('Unexpected evaluation partition')
    if len({c['record']['group'] for c in selection}) != len(selection):
        raise ValueError('Diagnostic cases share a recording group')
    verification = {'verified': True, 'cases': checked, 'control_matches_previous_personal_demo': True,
        'raw_control_inputs_and_all_confidence_channels_unchanged': True,
        'gate_only_accepted_coordinates_unchanged': True, 'frozen_checkpoint_and_sources_unchanged': True,
        'selected_validation_groups_distinct': True, 'test_used': False,
        'config_sha256': sha(HERE/'config.json'), 'results_sha256': sha(HERE/'results/evaluation.json')}
    save(HERE/'results/summary.json',summary)
    save(HERE/'results/verification.json',verification)
    print(summary)


if __name__=='__main__':main()
