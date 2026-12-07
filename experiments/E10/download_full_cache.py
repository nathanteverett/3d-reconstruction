"""Bring the completed private Modal cache to the Mac without launching compute."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import modal

HERE = Path(__file__).resolve().parent
OUT = HERE / 'cache/cuda_download'
EXPECTED_CONTRACT = 'ee6acb07d5eb81382177a65f33fead92f1fd441be13451de2093d2722b7a970c'


def main():
    inventory = json.loads((HERE / 'cache/modal_full_inventory.json').read_text())
    volume = modal.Volume.from_name('3d-reconstruction-e10-cache')
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def download(entry):
        relative = Path(entry['path']).relative_to('full')
        if '..' in relative.parts or relative.is_absolute():
            raise ValueError('Unsafe remote cache path')
        destination = OUT / relative
        if destination.exists():
            if destination.stat().st_size != entry['size']:
                raise ValueError(f'Existing download has wrong size: {relative}')
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + '.partial')
        for attempt in range(3):
            try:
                with temporary.open('wb') as stream:
                    volume.read_file_into_fileobj(entry['path'], stream)
                if temporary.stat().st_size != entry['size']:
                    raise ValueError('Downloaded file size differs from inventory')
                temporary.replace(destination)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download, entry) for entry in inventory]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 500 == 0:
                print(json.dumps({'downloaded_or_reused': count, 'total': len(inventory),
                                  'elapsed_seconds': round(time.perf_counter()-started, 1)}), flush=True)
    contract = json.loads((OUT / 'contract.json').read_text())
    if contract['sha256'] != EXPECTED_CONTRACT:
        raise ValueError('Original CUDA extraction contract differs')
    payload = {k: v for k, v in contract.items() if k != 'sha256'}
    if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != EXPECTED_CONTRACT:
        raise ValueError('Original extraction contract contents changed')
    clips = list((OUT/'clips').rglob('*.npz'))
    for path in clips:
        sidecar = json.loads(path.with_suffix('.json').read_text())
        if sidecar['contract_sha256'] != EXPECTED_CONTRACT:
            raise ValueError('Clip contract mismatch')
        if hashlib.sha256(path.read_bytes()).hexdigest() != sidecar['cache_sha256']:
            raise ValueError(f'Clip hash mismatch: {path}')
    if len(clips) != 5146:
        raise ValueError('Completed CUDA clip count changed')
    result = {'status': 'verified', 'files': len(inventory), 'clips': len(clips),
              'bytes': sum(entry['size'] for entry in inventory),
              'contract_sha256': EXPECTED_CONTRACT,
              'elapsed_seconds': time.perf_counter()-started,
              'cloud_compute_started': False, 'training_started': False}
    (HERE/'results/full_cache_download.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
