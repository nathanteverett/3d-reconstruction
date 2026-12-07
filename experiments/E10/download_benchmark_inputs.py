"""Fetch the three unchanged benchmark clips directly into the private cloud image."""
import hashlib
import struct
import zlib
from pathlib import Path

import requests

ARCHIVE_BYTES = 37531427849
URL = 'https://drive.usercontent.google.com/download?id=1xnQDxvTjS9D9eYJMWsizbsfHSvxTnCxp&export=download&confirm=t'
# name, ZIP local-header offset, compressed bytes, uncompressed bytes, CRC32, SHA256.
CLIPS = [
    ('skating', 8079473275, 3992575, 4051117, 2443687607,
     '8ed2b38aec18b934857dc5943db4ca911198761b0d1eb6b1fd6c03a8e89cf0c6'),
    ('running_rotated', 17460046651, 3934500, 3950142, 2278963328,
     '23a12b2b123acf0a05ed030313446fe83af04a2c325a84fea3d8dcf3edfdc666'),
    ('discus', 19952452825, 18241358, 18426441, 1595391183,
     '1f12e12679a4589e928cf7ac14e74c184244c20ac49ea76c56b3d547b838b0ea'),
]


def main():
    dest = Path('/inputs')
    dest.mkdir(exist_ok=True)
    for name, start, compressed_size, size, crc, digest in CLIPS:
        end = start + compressed_size + 8192
        response = requests.get(URL, headers={'Range': f'bytes={start}-{end-1}'}, timeout=90)
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{ARCHIVE_BYTES}':
            raise RuntimeError('Archive did not return the requested bounded byte range')
        data = response.content
        if data[:4] != b'PK\x03\x04':
            raise RuntimeError('Invalid ZIP header')
        name_size, extra_size = struct.unpack_from('<HH', data, 26)
        offset = 30 + name_size + extra_size
        content = zlib.decompress(data[offset:offset+compressed_size], -15)
        if len(content) != size or zlib.crc32(content) != crc or hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError('Cloud input differs from the locally inspected clip')
        (dest / f'{name}.mp4').write_bytes(content)
        print(f'Verified {name}: {size} bytes', flush=True)


if __name__ == '__main__':
    main()
