"""Check repeated source names against target trajectories, without model predictions."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    metadata = json.loads((HERE/'cache/all_metadata.json').read_text())
    records = {r['video']: r for r in json.loads((HERE/'cache/clip_manifest.json').read_text())}
    candidates = json.loads((HERE/'cache/split_review_candidates.json').read_text())
    comparisons, suspect, reviewed_keys = [], [], set()
    for candidate in candidates:
        by_camera = defaultdict(list)
        for name in candidate['videos']:
            by_camera[metadata[records[name]['metadata']]['cam']].append(name)
        for names in by_camera.values():
            arrays = {}
            for name in names:
                with np.load(HERE/'cache/full_local/clips'/Path(name).with_suffix('.npz'), allow_pickle=False) as saved:
                    arrays[name] = saved['y']
            for a, b in combinations(names, 2):
                if records[a]['partition'] == records[b]['partition']:
                    continue
                ma, mb = (metadata[records[n]['metadata']] for n in (a, b))
                if bool(ma.get('rotation_ccw_90')) != bool(mb.get('rotation_ccw_90')):
                    raise ValueError('Matching camera has inconsistent rotation')
                start = max(ma['source_start_frame'], mb['source_start_frame'])
                end = min(ma['source_end_frame'], mb['source_end_frame'])+1
                if end-start < 27:
                    continue
                ya = arrays[a][start-ma['source_start_frame']:end-ma['source_start_frame']].astype(np.float64)
                yb = arrays[b][start-mb['source_start_frame']:end-mb['source_start_frame']].astype(np.float64)
                frame_mse = np.nanmean((ya-yb)**2, axis=(1, 2))
                if not np.isfinite(frame_mse).all():
                    raise ValueError('No finite targets in comparison')
                prefix = np.r_[0., np.cumsum(frame_mse)]
                best_window_rmse_mm = float(np.sqrt(np.min((prefix[27:]-prefix[:-27])/27))*1000)
                item = {'a': a, 'b': b, 'frames': end-start,
                        'coordinate_rmse_mm_at_declared_source_indices': float(np.sqrt(frame_mse.mean())*1000),
                        'closest_27_frame_rmse_mm': best_window_rmse_mm}
                comparisons.append(item)
                reviewed_keys.add(tuple(candidate['source_key']))
                # A very tight duplicate screen, not a motion-similarity threshold.
                if best_window_rmse_mm <= .1:
                    suspect.append(item)
    private = {'comparisons': comparisons, 'suspected_matching_segments': suspect}
    (HERE/'cache/source_overlap_content_review.json').write_text(json.dumps(private, indent=2)+'\n')
    result = {'method': 'Same camera, same repeated source name, aligned declared source-frame indices; compare camera-relative 3D targets.',
        'source_name_candidates': len(candidates), 'source_keys_with_comparable_27_frame_content': len(reviewed_keys),
        'cross_partition_camera_pairs_compared': len(comparisons),
        'suspected_matching_27_frame_segments_at_0_1_mm': len(suspect),
        'smallest_27_frame_coordinate_rmse_mm': min(c['closest_27_frame_rmse_mm'] for c in comparisons),
        'label_content_screen_passed': not suspect,
        'split_independence_certified': False, 'model_predictions_used': False,
        'limitations': ['Different trajectories under reused names do not prove all performances are independent.',
            'Does not search for renamed recordings, shifted frame numbering, or near-duplicate performances.',
            'Use the supplied release split; make no unseen-athlete or unseen-action claim.']}
    (HERE/'results/source_overlap_content_review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if suspect:
        raise RuntimeError('Potential shared performance segments require review before training')


if __name__ == '__main__':
    main()
