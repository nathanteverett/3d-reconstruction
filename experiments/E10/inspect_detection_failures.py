"""Download verified source clips and decode the first recorded failure per clip."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import struct
import time
import zipfile
import zlib

import cv2
import requests

HERE = Path(__file__).resolve().parent
OUT = HERE/'cache/failure_review_2026-12-01'
ARCHIVE_BYTES = 37531427849
URL = 'https://drive.usercontent.google.com/download?id=1xnQDxvTjS9D9eYJMWsizbsfHSvxTnCxp&export=download&confirm=t'


def fetch(entry):
    path = OUT/'source'/entry['name']
    if path.exists():
        content = path.read_bytes()
        if len(content) == entry['bytes'] and zlib.crc32(content) == entry['crc32']:
            return path
        raise ValueError(f'Existing source failed integrity check: {path}')
    start = entry['header_offset']
    end = min(ARCHIVE_BYTES, start+entry['compressed_bytes']+8192)
    for attempt in range(3):
        try:
            response = requests.get(URL, headers={'Range': f'bytes={start}-{end-1}'}, timeout=60)
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{ARCHIVE_BYTES}':
                raise ValueError('Unexpected archive byte range')
            data = response.content
            if data[:4] != b'PK\x03\x04':
                raise ValueError('Invalid ZIP header')
            name_size, extra_size = struct.unpack_from('<HH', data, 26)
            if data[30:30+name_size].decode('utf-8') != entry['name']:
                raise ValueError('ZIP member identity mismatch')
            offset = 30+name_size+extra_size
            compressed = data[offset:offset+entry['compressed_bytes']]
            if entry['compression'] == zipfile.ZIP_DEFLATED:
                content = zlib.decompress(compressed, -15)
            elif entry['compression'] == zipfile.ZIP_STORED:
                content = compressed
            else:
                raise ValueError('Unsupported ZIP method')
            if len(content) != entry['bytes'] or zlib.crc32(content) != entry['crc32']:
                raise ValueError('Source length or CRC mismatch')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return path
        except (requests.RequestException, ValueError, zlib.error):
            if attempt == 2:
                raise
            time.sleep(attempt+1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    job = json.loads((HERE/'cache/overnight/launch.json').read_text())['job_id']
    failures = []
    for p in sorted((HERE/'cache/overnight'/job/'history/round_2').glob('shard_*_report.json')):
        failures.extend(json.loads(p.read_text())['failures'])
    entries = {e['name']: e for e in json.loads((HERE/'cache/archive_index.json').read_text())}
    metadata = json.loads((HERE/'cache/all_metadata.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(fetch, [entries[f['video']] for f in failures]))
    records = []
    for failure, path in zip(failures, paths):
        name = failure['video']
        meta = metadata[name[:-4]+'.json']
        record = {**failure, 'local_video': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'fps': meta['fps'], 'expected_frames': meta['source_end_frame']-meta['source_start_frame']+1}
        match = re.search(r'No person detection at frame (\d+)', failure['error'])
        if match:
            index = int(match[1])
            selected = {max(0, index-5), index, min(record['expected_frames']-1, index+5)}
            directory = OUT/'frames'/Path(name).parent/path.stem
            directory.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(path))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            saved, count = {}, 0
            # Sequential decoding exactly matches the extractor's frame indexing.
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if count in selected:
                    dest = directory/f'frame_{count:04d}.png'
                    if not cv2.imwrite(str(dest), frame):
                        raise RuntimeError('Could not save frame')
                    saved[str(count)] = str(dest)
                count += 1
            cap.release()
            if count != record['expected_frames'] or abs(actual_fps-meta['fps']) > .01 or set(map(int, saved)) != selected:
                raise ValueError(f'Decoded frame count/rate mismatch: {name}')
            record.update(failed_frame_index_zero_based=index, clip_time_seconds=index/meta['fps'],
                          source_frame_index=meta['source_start_frame']+index, frames=saved,
                          decoded_frames=count, failure_threshold=.3)
        records.append(record)
        print(json.dumps({'video': name, 'download_verified': True, 'failed_frame': record.get('failed_frame_index_zero_based')}), flush=True)
    (OUT/'review_manifest.json').write_text(json.dumps({'scope': 'First logged failed detector frame per clip, plus neighboring frames; no inference policy changed.',
        'frame_indexing': 'zero-based clip frames', 'clips': records}, indent=2)+'\n')


if __name__ == '__main__':
    main()
