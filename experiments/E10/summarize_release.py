"""Summarize complete raw-release metadata; preserve supplied partitions."""
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    source = HERE / 'cache/all_metadata.json'
    metadata = json.loads(source.read_text())
    index = json.loads((HERE / 'cache/archive_index.json').read_text())
    by_name = {e['name']: e for e in index}
    rig = json.loads((ROOT / 'analysis/data_audit_2026-11-30/reference/rig.json').read_text())
    stats = collections.defaultdict(collections.Counter)
    groups, fingerprints = collections.defaultdict(list), collections.defaultdict(list)
    clips, failures = [], []
    for name, meta in sorted(metadata.items()):
        match = re.fullmatch(r'data/(train_set|valid_set|test_set)/([^/]+)/(.+?)_(\d+)_cam_(\d+)\.json', name)
        if not match:
            raise ValueError(f'Unexpected name: {name}')
        partition, directory, action, trial, view = match.groups()
        frames = int(meta['source_end_frame'] - meta['source_start_frame'] + 1)
        if frames <= 0:
            raise ValueError(f'Invalid source frame range: {name}')
        names = meta['keypoint_name']
        body = rig['COCO_RM' if meta['type'] == 'rm' else 'COCO']
        mapping = [['L_Tragion', 'R_Tragion']] + [body[str(j)] for j in range(5, 17)]
        missing = sorted({n for points in mapping for n in points if n not in names})
        if missing:
            failures.append({'metadata': name, 'missing_target_names': missing})
        base = name[:-5]
        video, raw = by_name[base + '.mp4'], by_name[base + '.npy']
        fingerprint = (raw['bytes'], raw['crc32'])
        fingerprints[fingerprint].append(name)
        group = f'{partition}/{directory}/{action}_{trial}'
        groups[group].append(name)
        item = {'metadata': name, 'video': base + '.mp4', 'raw_targets': base + '.npy',
                'partition': partition, 'group': group, 'action': action,
                'fps': meta['fps'], 'expected_frames_from_metadata': frames,
                'full_windows_T27': max(0, frames - 26),
                'rotation_ccw_90': bool(meta.get('rotation_ccw_90', False)),
                'video_bytes': video['bytes'], 'video_crc32': video['crc32'],
                'raw_bytes': raw['bytes'], 'raw_crc32': raw['crc32'],
                'mapping_names_available': not missing}
        clips.append(item)
        stats[partition].update({'camera_views': 1, 'frames_from_metadata': frames,
            'full_windows_T27': item['full_windows_T27'], 'video_bytes': video['bytes'],
            'rotated_views': int(item['rotation_ccw_90']), 'shorter_than_context': int(frames < 27)})
    cross = [names for names in fingerprints.values() if len({n.split('/')[1] for n in names}) > 1]
    for partition in stats:
        stats[partition]['filename_groups'] = sum(g.startswith(partition + '/') for g in groups)
    summary = {'metadata_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'partitions': {k: dict(v) for k, v in stats.items()},
               'total_camera_views': len(clips), 'total_frames_from_metadata': sum(c['expected_frames_from_metadata'] for c in clips),
               'missing_mapping_names': failures, 'raw_size_crc_fingerprints_crossing_partitions': len(cross),
               'verification_scope': 'All metadata and ZIP inventory; decoded video lengths, target validity, '
                   'content overlap, and persistent athlete identity still require checks. CRC/size is only an exact-file screen.',
               'gpu_benchmark_done': False, 'cloud_spend_usd': 0}
    (HERE / 'cache/clip_manifest.json').write_text(json.dumps(clips, indent=2) + '\n')
    dest = HERE / 'results'
    dest.mkdir(exist_ok=True)
    (dest / 'release_inventory.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
