"""Coverage and scheduling checks for the one-off overnight extraction."""
import hashlib
import json
from pathlib import Path


def scan_cache(root, expected, contract_hash, *, verify_hashes=False):
    root = Path(root)
    complete, missing, errors = {}, [], []
    for name, frames in sorted(expected.items()):
        path = root/'clips'/Path(name).with_suffix('.npz')
        sidecar = path.with_suffix('.json')
        if not path.exists() or not sidecar.exists():
            missing.append(name)
            continue
        try:
            record = json.loads(sidecar.read_text())
            if (record['video'] != name or record['frames'] != frames or
                    record['contract_sha256'] != contract_hash):
                raise ValueError('Clip identity, frame count, or extraction contract differs')
            if verify_hashes:
                h = hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda: f.read(1024*1024), b''):
                        h.update(block)
                if h.hexdigest() != record['cache_sha256']:
                    raise ValueError('Cached file hash differs')
            complete[name] = frames
        except (KeyError, ValueError, OSError) as error:
            errors.append({'video': name, 'error': str(error)})
    return {'complete': complete, 'missing': missing, 'integrity_errors': errors,
            'completed_clips': len(complete), 'completed_frames': sum(complete.values()),
            'expected_clips': len(expected), 'expected_frames': sum(expected.values())}


def pending_shards(expected, coverage, shards=4):
    if coverage['integrity_errors']:
        raise ValueError('Integrity errors require inspection before any continuation')
    absent = set(coverage['missing'])
    return sorted({i % shards for i, name in enumerate(sorted(expected)) if name in absent})


def is_complete(coverage):
    return (not coverage['missing'] and not coverage['integrity_errors'] and
            coverage['completed_clips'] == coverage['expected_clips'] and
            coverage['completed_frames'] == coverage['expected_frames'])


def stage_action(expected, coverage, rounds_completed, max_rounds=2):
    if coverage['integrity_errors']:
        return 'needs_review', []
    if is_complete(coverage):
        return 'complete', []
    if rounds_completed >= max_rounds:
        return 'needs_review', []
    return 'continue', pending_shards(expected, coverage)
