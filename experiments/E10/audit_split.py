"""Metadata-only split screening; repeated source names are candidates, not proof."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    manifest_path = HERE/'cache/clip_manifest.json'
    records = json.loads(manifest_path.read_text())
    metadata = json.loads((HERE/'cache/all_metadata.json').read_text())
    groups, sources, fingerprints = defaultdict(list), defaultdict(list), defaultdict(list)
    errors = []
    for r in records:
        m = metadata[r['metadata']]
        if not r['video'].startswith('data/'+r['partition']+'/') or not r['group'].startswith(r['partition']+'/'):
            errors.append(r['video'])
        groups[r['group']].append(r)
        sources[(m['type'], r['group'].split('/')[1], m['source_file'])].append(r)
        fingerprints[(r['raw_bytes'], r['raw_crc32'])].append(r)
    collisions = {k: rows for k, rows in sources.items() if len({r['partition'] for r in rows}) > 1}
    exact = [rows for rows in fingerprints.values() if len({r['partition'] for r in rows}) > 1]
    candidates = []
    for key, rows in collisions.items():
        overlaps = 0
        for i, a in enumerate(rows):
            ma = metadata[a['metadata']]
            for b in rows[i+1:]:
                if a['partition'] == b['partition']:
                    continue
                mb = metadata[b['metadata']]
                if max(ma['source_start_frame'], mb['source_start_frame']) <= min(ma['source_end_frame'], mb['source_end_frame']):
                    overlaps += 1
        candidates.append({'source_key': key, 'videos': [r['video'] for r in rows],
                           'cross_partition_range_overlap_pairs': overlaps})
    # Source identities and filenames stay in the private cache, not a W&B artifact.
    (HERE/'cache/split_review_candidates.json').write_text(json.dumps(candidates, indent=2)+'\n')
    by_partition = {}
    for partition in ['train_set', 'valid_set', 'test_set']:
        subset = [r for r in records if r['partition'] == partition]
        partition_groups = [rows for g, rows in groups.items() if g.startswith(partition+'/')]
        by_partition[partition] = {'clips': len(subset), 'groups': len(partition_groups),
            'frames': sum(r['expected_frames_from_metadata'] for r in subset),
            'windows_T27': sum(r['full_windows_T27'] for r in subset),
            'groups_by_action': dict(sorted(Counter(rows[0]['action'] for rows in partition_groups).items())),
            'fps_counts': dict(Counter(str(r['fps']) for r in subset))}
    summary = {'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
               'partition_identity_errors': len(errors), 'duplicate_video_ids': len(records)-len({r['video'] for r in records}),
               'exact_raw_size_crc_collisions_crossing_partitions': len(exact),
               'source_name_candidates_crossing_partitions': len(collisions),
               'source_name_candidates_with_overlapping_ranges': sum(c['cross_partition_range_overlap_pairs'] > 0 for c in candidates),
               'partitions': by_partition, 'split_independence_verified': False,
               'interpretation': 'Reused source names/ranges require provenance review; filenames can restart in different partitions. '
                   'Neither absence of identical raw files nor distinct partition-prefixed group keys proves independent performances. '
                   'No repartitioning, filtering, or unseen-athlete claim is made.'}
    (HERE/'results/split_preparation.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'partitions'}, indent=2))


if __name__ == '__main__':
    main()
