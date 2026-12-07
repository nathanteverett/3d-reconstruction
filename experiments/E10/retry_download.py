"""One authorized retry of the HTTP-503 clip with the unchanged CUDA frontend."""
import json
from pathlib import Path
import sys

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modal_extract import image, volume

app = modal.App('3d-reconstruction-e10-download-retry')


@app.function(image=image, gpu='L4', cpu=(4, 4), memory=(16384, 16384),
              volumes={'/cache': volume}, timeout=120, startup_timeout=180,
              max_containers=1, retries=0, scaledown_window=2,
              include_source=False, serialized=True)
def retry():
    import hashlib
    import json
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path
    begin = time.monotonic()
    video = 'data/valid_set/S1/Lutz_9_cam_5.mp4'
    full = Path('/cache/full')
    output = Path('/cache/download_retry_2026_12_01')
    volume.reload()
    contract = json.loads((full/'contract.json').read_text())
    for relative, digest in contract['sources'].items():
        if hashlib.sha256((Path('/workspace')/relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen extraction source differs')
    dest = full/'clips'/Path(video).with_suffix('.npz')
    if dest.exists() or dest.with_suffix('.json').exists():
        raise RuntimeError('Destination already exists; inspect before overwriting')
    try:
        subprocess.run([sys.executable, '/workspace/experiments/E10/extract_release.py',
                        '--output', str(output), '--batch-size', '16', '--shard', '0', '--shards', '1',
                        '--only', video, '--runtime-seconds', '90'], check=True, timeout=100)
        report = json.loads((output/'shard_0_report.json').read_text())
        if report['failures'] or report['remaining'] or len(report['completed']) != 1:
            return {'status': 'needs_review', 'failures': report['failures'], 'report': str(output/'shard_0_report.json')}
        source = output/'clips'/Path(video).with_suffix('.npz')
        record = json.loads(source.with_suffix('.json').read_text())
        if (record['video'] != video or record['frames'] != 250 or record['contract_sha256'] != contract['sha256']
                or hashlib.sha256(source.read_bytes()).hexdigest() != record['cache_sha256']):
            raise ValueError('Retry does not match the original cache contract')
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_suffix('.retry.npz')
        shutil.copyfile(source, pending)
        pending.replace(dest)
        shutil.copyfile(source.with_suffix('.json'), dest.with_suffix('.json'))
        return {'status': 'recovered', 'frames': record['frames'], 'contract_sha256': contract['sha256'],
                'cache_sha256': record['cache_sha256'], 'elapsed_seconds': time.monotonic()-begin,
                'training_started': False, 'frontend_changed': False}
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    output = HERE/'results/download_retry_2026_12_01.json'
    if output.exists():
        raise RuntimeError('Preserve the prior retry outcome before a new attempt')
    result = retry.remote()
    result['modal_app_id'] = app.app_id
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
