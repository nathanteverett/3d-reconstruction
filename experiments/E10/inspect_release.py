"""Read all release metadata with bounded ranges; no videos or pose inference."""
import concurrent.futures
import io
import json
import re
import struct
import sys
import threading
import time
import zlib
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis/data_audit_2026-11-30'))
from fetch_samples import RemoteFile, ARCHIVES

LOCAL = threading.local()


def retrieve(entry, file_id, size):
    dest = HERE / 'cache/release_metadata' / entry['name']
    if dest.exists():
        return entry['name'], json.loads(dest.read_text())
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
    start = entry['header_offset']
    # Header is 30 bytes plus a variable filename/extra field; zip names are bounded here.
    end = min(size, start + entry['compressed_bytes'] + 8192)
    for attempt in range(4):
        try:
            response = LOCAL.session.get(url, headers={'Range': f'bytes={start}-{end-1}'}, timeout=45)
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{size}':
                raise RuntimeError('Unexpected remote range response')
            data = response.content
            if data[:4] != b'PK\x03\x04':
                raise RuntimeError('Missing ZIP member header')
            name_size, extra_size = struct.unpack_from('<HH', data, 26)
            offset = 30 + name_size + extra_size
            compressed = data[offset:offset + entry['compressed_bytes']]
            if len(compressed) != entry['compressed_bytes']:
                raise RuntimeError('Incomplete ZIP member')
            if entry['compression'] == zipfile.ZIP_DEFLATED:
                content = zlib.decompress(compressed, -15)
            elif entry['compression'] == zipfile.ZIP_STORED:
                content = compressed
            else:
                raise RuntimeError('Unsupported ZIP compression')
            if len(content) != entry['bytes'] or zlib.crc32(content) != entry['crc32']:
                raise RuntimeError('ZIP member verification failed')
            result = json.loads(content)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            return entry['name'], result
        except (requests.RequestException, RuntimeError, zlib.error):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def main():
    cache = HERE / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    file_id, size = ARCHIVES['raw']
    index_file = cache / 'archive_index.json'
    if index_file.exists():
        index = json.loads(index_file.read_text())
    else:
        remote = RemoteFile(file_id, size)
        with zipfile.ZipFile(remote) as archive:
            index = [{'name': e.filename, 'bytes': e.file_size, 'compressed_bytes': e.compress_size,
                      'crc32': e.CRC, 'header_offset': e.header_offset, 'compression': e.compress_type}
                     for e in archive.infolist()]
        index_file.write_text(json.dumps(index, indent=2) + '\n')
    metadata = [e for e in index if re.fullmatch(r'data/(train_set|valid_set|test_set)/[^/]+/[^/]+\.json', e['name'])]
    print(f'Inspecting {len(metadata)} metadata files; archive videos are not downloaded.', flush=True)
    begin = time.perf_counter()
    records = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(retrieve, e, file_id, size) for e in metadata]
        for future in concurrent.futures.as_completed(futures):
            name, result = future.result()
            records[name] = result
            if len(records) % 100 == 0:
                print(f'Metadata {len(records)}/{len(metadata)}, elapsed {time.perf_counter()-begin:.1f}s', flush=True)
    (cache / 'all_metadata.json').write_text(json.dumps(records, indent=2) + '\n')
    print(f'Metadata complete: {len(records)} files', flush=True)


if __name__ == '__main__':
    main()
