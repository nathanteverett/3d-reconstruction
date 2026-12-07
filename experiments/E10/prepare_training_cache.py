"""Assemble a versioned local cache, retaining original CUDA and recovery provenance."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np

from data import ClipCache, audit_cache, read_manifest
from target_geometry import construct_targets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = HERE/'cache/cuda_download'
OUT = HERE/'cache/full_local'
TRIAL = HERE/'cache/crop_interpolation_trial_2026-12-01/poses'
RECOVERED = HERE/'cache/local_failure_retry_2026-12-01/candidate'
SOURCE = HERE/'cache/failure_review_2026-12-01/source'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_immutable(path, value):
    content = json.dumps(value, indent=2, allow_nan=False)+'\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f'Preserve existing version before changing it: {path}')
    path.write_text(content)


def main():
    download = read(HERE/'results/full_cache_download.json')
    if download['status'] != 'verified' or download['clips'] != 5146:
        raise ValueError('CUDA download has not passed verification')
    original_contract = read(CUDA/'contract.json')
    for relative, digest in original_contract['sources'].items():
        if sha(ROOT/relative) != digest:
            raise ValueError('Frozen extraction source changed')
    records = read(HERE/'cache/clip_manifest.json')
    metadata = read(HERE/'cache/all_metadata.json')
    cameras = read(ROOT/'analysis/data_audit_2026-11-30/reference/cam_param.json')
    rig = read(ROOT/'analysis/data_audit_2026-11-30/reference/rig.json')
    recovery = {}
    for r in records:
        relative = Path(r['video']).with_suffix('.npz')
        if (CUDA/'clips'/relative).exists():
            continue
        source = TRIAL/relative if (TRIAL/relative).exists() else RECOVERED/relative
        sidecar = read(source.with_suffix('.json'))
        digest = sidecar.get('pose_cache_sha256', sidecar.get('cache_sha256'))
        if sha(source) != digest:
            raise ValueError('Reviewed recovery poses changed')
        raw_path = SOURCE/r['raw_targets']
        raw_bytes = raw_path.read_bytes()
        if len(raw_bytes) != r['raw_bytes'] or zlib.crc32(raw_bytes) != r['raw_crc32']:
            raise ValueError('Recovered source labels failed release CRC verification')
        recovery[r['video']] = {'pose_sha256': digest, 'source_sidecar_sha256': sha(source.with_suffix('.json')),
            'raw_targets_sha256': sha(raw_path), 'method': 'interpolated_crop' if source.is_relative_to(TRIAL) else 'local_retry',
            'interpolated_frames': sidecar.get('interpolated_frames', 0), 'device': 'mps', 'batch_size': 8}
    if len(recovery) != 8 or sum(v['interpolated_frames'] for v in recovery.values()) != 24:
        raise ValueError('Recovery scope differs from reviewed eight clips / 24 frames')
    contract = {'kind': 'prepared_training_cache_with_explicit_mixed_backend_provenance',
        'original_cuda_contract_sha256': original_contract['sha256'],
        'manifest_sha256': sha(HERE/'cache/clip_manifest.json'),
        'preparation_source_sha256': sha(Path(__file__)), 'recovery': recovery,
        'policy': 'Retain reviewed inputs and confidence unchanged; recover only the existing nine bracketed gaps.',
        'original_cuda_cache_modified': False}
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    save_immutable(OUT/'contract.json', {**contract, 'sha256': digest})
    index, backend_counts = [], Counter()
    for r in records:
        relative = Path(r['video']).with_suffix('.npz')
        dest = OUT/'clips'/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if r['video'] not in recovery:
            source = CUDA/'clips'/relative
            source_record = read(source.with_suffix('.json'))
            if sha(source) != source_record['cache_sha256']:
                raise ValueError('Downloaded CUDA cache hash differs')
            if not dest.exists():
                os.link(source, dest)
            elif sha(dest) != sha(source):
                raise ValueError('Existing prepared CUDA file differs')
            provenance = {'device': 'cuda', 'batch_size': 16, 'method': 'original_extraction',
                          'original_contract_sha256': original_contract['sha256'],
                          'source_sidecar_sha256': sha(source.with_suffix('.json'))}
            valid_count, total_count = source_record['valid_targets'], source_record['total_targets']
        else:
            info = recovery[r['video']]
            source = (TRIAL if info['method'] == 'interpolated_crop' else RECOVERED)/relative
            with np.load(source, allow_pickle=False) as saved:
                arrays = {k: saved[k] for k in saved.files}
            meta = metadata[r['metadata']]
            size = (meta['video_height'], meta['video_width']) if meta.get('rotation_ccw_90') else (meta['video_width'], meta['video_height'])
            y, valid, _, _ = construct_targets(np.load(SOURCE/r['raw_targets'], allow_pickle=False), meta, cameras, rig, size)
            if 'y' in arrays:
                np.testing.assert_allclose(arrays['y'], y, rtol=0, atol=0, equal_nan=True)
                np.testing.assert_array_equal(arrays['valid'], valid)
            arrays.update(y=y, valid=valid)
            arrays.setdefault('interpolated_crop', np.zeros(len(y), dtype=bool))
            if int(arrays['interpolated_crop'].sum()) != info['interpolated_frames']:
                raise ValueError('Recovery frame flags differ')
            if not dest.exists():
                np.savez_compressed(dest, **arrays)
            with np.load(dest, allow_pickle=False) as saved:
                for key, value in arrays.items():
                    np.testing.assert_array_equal(saved[key], value)
            source_record = read(source.with_suffix('.json'))
            provenance = info
            valid_count, total_count = int(valid.sum()), valid.size
        backend_counts[provenance['device']] += 1
        sidecar = {'video': r['video'], 'frames': r['expected_frames_from_metadata'],
            'contract_sha256': digest, 'cache_sha256': sha(dest),
            'valid_targets': valid_count, 'total_targets': total_count,
            'provenance': provenance, 'source_record': source_record}
        save_immutable(dest.with_suffix('.json'), sidecar)
        index.append({'video': r['video'], 'cache_sha256': sidecar['cache_sha256'],
                      'sidecar_sha256': sha(dest.with_suffix('.json'))})
    save_immutable(OUT/'file_index.json', index)
    partitions = {}
    for partition in ['train_set', 'valid_set', 'test_set']:
        cache = ClipCache(OUT, read_manifest(HERE/'cache/clip_manifest.json', partition))
        partitions[partition] = audit_cache(cache)
        if not partitions[partition]['cache_ready']:
            raise ValueError(f'Prepared data failed audit: {partitions[partition]}')
    result = {'status': 'verified', 'prepared_contract_sha256': digest,
        'file_index_sha256': sha(OUT/'file_index.json'), 'partitions': partitions,
        'clips': len(records), 'frames': sum(v['frames'] for v in partitions.values()),
        'backend_clip_counts': dict(backend_counts), 'recovered_clips': len(recovery),
        'interpolated_crop_frames': 24, 'confidence_unchanged': True,
        'original_cuda_cache_modified': False, 'training_started': False,
        'split_policy': 'original_supplied_partitions', 'split_independence_certified': False}
    save_immutable(HERE/'results/training_cache_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
