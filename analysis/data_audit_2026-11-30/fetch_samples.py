"""Read selected official AP3D archive members using bounded HTTP ranges."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import requests

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    'raw': ('1xnQDxvTjS9D9eYJMWsizbsfHSvxTnCxp', 37531427849),
    'pose2d': ('13ISVY8G_NxrwLWFdxyTlOUhSyxVJsd93', 31248920285),
}

class RemoteFile(io.RawIOBase):
    def __init__(self, file_id, size):
        self.url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
        self.size, self.pos, self.bytes_read = size, 0, 0
        self.session = requests.Session()
        self.cache = []
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size-self.pos
        n = min(n, self.size-self.pos)
        if n <= 0: return b''
        start, end = self.pos, self.pos+n
        for lo, buf in self.cache:
            if lo <= start and end <= lo+len(buf):
                self.pos = end
                return buf[start-lo:end-lo]
        if n > 120_000_000:
            raise ValueError('Audit download bound exceeded')
        fetch_end = min(self.size, max(end, start+262144))
        with self.session.get(self.url, headers={'Range':f'bytes={start}-{fetch_end-1}'}, stream=True, timeout=90) as response:
            if response.status_code != 206:
                raise RuntimeError(f'Expected partial content, got {response.status_code}')
            if response.headers.get('Content-Range') != f'bytes {start}-{fetch_end-1}/{self.size}':
                raise RuntimeError('Unexpected byte range')
            data = response.content
        if len(data) != fetch_end-start: raise RuntimeError('Truncated range')
        self.bytes_read += len(data)
        self.cache.append((start,data))
        self.cache = self.cache[-6:]
        self.pos = end
        return data[:n]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',default='raw',choices=ARCHIVES)
    parser.add_argument('--select',nargs='*',default=[])
    args=parser.parse_args()
    file_id,size=ARCHIVES[args.archive]
    remote=RemoteFile(file_id,size)
    with zipfile.ZipFile(remote) as archive:
        index=[{'name':i.filename,'bytes':i.file_size,'compressed_bytes':i.compress_size,'crc32':f'{i.CRC:08x}'} for i in archive.infolist()]
        (ROOT/f'{args.archive}_archive_index.json').write_text(json.dumps(index,indent=2))
        print('archive_members:',len(index),flush=True)
        records=[]
        for name in args.select:
            entry=archive.getinfo(name)
            if entry.file_size > 120_000_000: raise ValueError('Member exceeds audit size bound')
            out=ROOT/'samples'/args.archive/name
            if not out.resolve().is_relative_to((ROOT/'samples').resolve()): raise ValueError('Unsafe path')
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                content=archive.read(name)
                out.write_bytes(content)
            else:
                content=out.read_bytes()
            records.append({'archive_file_id':file_id,'member':name,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
            print('saved:',name,len(content),flush=True)
        manifests=ROOT/f'{args.archive}_sample_manifest.json'
        previous=json.loads(manifests.read_text()) if manifests.exists() else []
        keyed={x['member']:x for x in previous+records}
        manifests.write_text(json.dumps(list(keyed.values()),indent=2))
    print('http_bytes_received:',remote.bytes_read,flush=True)

if __name__=='__main__': main()
