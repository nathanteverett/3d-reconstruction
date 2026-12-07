"""Freeze length eligibility and derive E07's score on the common validation set."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
sys.path.insert(0, str(ROOT/'src'))
sys.path.append(str(ROOT/'experiments/E02'))
sys.path.append(str(ROOT/'experiments/E04'))
from protocol import BASE, CONTROL, read, sha, eligible_records, baseline_checkpoint
from data import read_manifest, ClipCache
from inputs import OcclusionCache


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    cfg = read(HERE/'config.json')
    baseline_checkpoint(cfg)  # Check the actual selected checkpoint before deriving a reference.
    coverage = {'context': cfg['context'], 'policy': cfg['short_clip_policy'],
                'split_manifest_sha256': sha(BASE/'cache/clip_manifest.json'), 'test_used': False,
                'partitions': {}}
    for partition in ['train_set', 'valid_set']:
        all_records = read_manifest(BASE/'cache/clip_manifest.json', partition)
        kept = eligible_records(all_records, cfg['context'])
        short = [r for r in all_records if r not in kept]
        coverage['partitions'][partition] = {
            'total_clips': len(all_records), 'included_clips': len(kept),
            'included_frames': sum(r['expected_frames_from_metadata'] for r in kept),
            'windows': sum(r['expected_frames_from_metadata']-cfg['context']+1 for r in kept),
            'excluded_frames': sum(r['expected_frames_from_metadata'] for r in short),
            'included_videos': [r['video'] for r in kept],
            'excluded': [{k:r[k] for k in ['video','group','action','fps','expected_frames_from_metadata']} for r in short]}
    train = coverage['partitions']['train_set']; valid = coverage['partitions']['valid_set']
    assert (train['included_clips'], train['windows']) == (cfg['expected_training_clips'], cfg['expected_training_windows'])
    assert (valid['included_clips'], valid['included_frames'], valid['windows']) == (
        cfg['expected_validation_clips'],cfg['expected_validation_frames'],cfg['expected_validation_windows'])
    assert math.ceil(train['windows']/cfg['batch_size'])*cfg['epochs'] == cfg['total_updates']
    save(HERE/'results/coverage.json', coverage)

    out = CONTROL/'runs'/cfg['baseline_run']
    comparison = read(out/'comparison.json')
    verification = read(out/'comparison_verification.json')
    if verification['comparison_sha256'] != sha(out/'comparison.json'):
        raise ValueError('E07 comparison digest changed')
    full = comparison['overall']['alternating_original']['position_mm']
    assert abs(full['coordinate_rmse']-cfg['baseline_full_validation_rmse_mm']) < 1e-8
    identity = read(out/'comparison_cache/identity.json')
    assert identity['checkpoint_sha256'] == cfg['baseline_checkpoint_sha256']
    import hashlib
    identity_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    all_valid = read_manifest(BASE/'cache/clip_manifest.json','valid_set')
    cache = ClipCache(BASE/'cache/full_local',all_valid,context=1)
    occlusions = OcclusionCache(ROOT/'experiments/E04/cache',all_valid,BASE/'cache/full_local')
    removed_sse = 0.; removed_coordinates = 0; proofs = []
    for index,r in enumerate(all_valid):
        if r['expected_frames_from_metadata'] >= cfg['context']:
            continue
        path = out/'comparison_cache'/f'validation_{index:04d}.npz'
        sidecar = read(path.with_suffix('.json'))
        assert sidecar['identity_hash'] == identity_hash and sidecar['output_sha256'] == sha(path)
        x,y,mask = cache.load(r['video'])
        matched,_ = occlusions.overlay(x,r['video'],0,'clean')
        changed,_ = occlusions.overlay(x,r['video'],0,'occluded')
        assert sidecar['input_sha256'] == hashlib.sha256(x.tobytes()+matched.tobytes()+changed.tobytes()+y.tobytes()+mask.tobytes()).hexdigest()
        with np.load(path,allow_pickle=False) as saved:
            pred = saved['predictions'][3]  # E07 original; E07 evaluator's frozen condition order.
        sse = float(np.square(pred[mask]-y[mask]).sum())
        count = int(mask.sum())*3
        removed_sse += sse; removed_coordinates += count
        proofs.append({'video':r['video'],'cache_sha256':sha(path),'coordinates':count,'sse_m2':sse})
    full_coordinates = full['observations']*3
    full_sse = (full['coordinate_rmse']/1000)**2*full_coordinates
    expected = math.sqrt((full_sse-removed_sse)/(full_coordinates-removed_coordinates))*1000
    reference = {'baseline_run':cfg['baseline_run'],'baseline_checkpoint_sha256':cfg['baseline_checkpoint_sha256'],
        'source_comparison_sha256':sha(out/'comparison.json'),'source_cache_identity_sha256':sha(out/'comparison_cache/identity.json'),
        'full_validation_coordinate_rmse_mm':full['coordinate_rmse'],
        'common_validation_coordinate_rmse_mm':expected,'common_valid_coordinates':full_coordinates-removed_coordinates,
        'clips':valid['included_clips'],'frames':valid['included_frames'],'excluded_validation_proofs':proofs,
        'method':'Subtract the two length-ineligible clips from E07 aggregate squared error and valid-coordinate counts; verify cached input/output digests. Reproduce independently by full control inference after training.',
        'test_used':False}
    save(HERE/'results/baseline_reference.json',reference)
    cfg['baseline_validation_rmse_mm'] = expected
    save(HERE/'config.json',cfg)
    print(json.dumps({'train_clips':train['included_clips'],'windows':train['windows'],'updates':cfg['total_updates'],
        'validation_clips':valid['included_clips'],'validation_frames':valid['included_frames'],
        'baseline_common_validation_rmse_mm':expected},indent=2))


if __name__ == '__main__':
    main()
