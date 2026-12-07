"""Deploy one bounded continuation job; it has no recurring schedule or endpoint."""
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from modal_extract import image as worker_image, volume

app = modal.App('3d-reconstruction-e10-overnight')
control_volume = modal.Volume.from_name('3d-reconstruction-e10-control', create_if_missing=True, version=2)
controller_image = (modal.Image.debian_slim(python_version='3.12')
                    .pip_install('wandb==0.31.2')
                    .env({'WANDB_MODE': 'offline', 'WANDB_BASE_URL': 'https://api.forge.coreweave.com'})
                    .add_local_file(HERE/'cache/continuation_manifest.json', '/opt/e10/expected.json'))
for name in ['overnight_controller.py', 'continuation_policy.py']:
    controller_image = controller_image.add_local_file(HERE/name, '/opt/e10/'+name)
for path in [HERE/'modal_overnight.py', HERE/'overnight_controller.py', HERE/'continuation_policy.py',
             HERE/'modal_extract.py', HERE/'extract_release.py', HERE/'PLAN.md', ROOT/'ROADMAP.md']:
    controller_image = controller_image.add_local_file(path, '/opt/e10/artifacts/'+path.name)


@app.function(image=worker_image, gpu='L4', cpu=(4, 4), memory=(16384, 16384),
              volumes={'/cache': volume, '/control': control_volume}, timeout=14700, startup_timeout=300,
              max_containers=4, retries=0, scaledown_window=2,
              include_source=False, serialized=True)
def extract_next(job_id, round_number, shard):
    import hashlib
    import json
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path
    import modal
    state_store = modal.Dict.from_name('3d-reconstruction-e10-overnight-state', create_if_missing=True)
    if round_number not in (1, 2) or shard not in range(4):
        raise ValueError('Only two continuation rounds and four shards are authorized')
    call_id = modal.current_function_call_id()
    key = f'{job_id}/round-{round_number}/shard-{shard}'
    if not state_store.put(key, call_id, skip_if_exists=True) and state_store[key] != call_id:
        return {'duplicate_call': state_store[key]}
    volume.reload()
    contract = json.loads(Path('/cache/full/contract.json').read_text())
    for relative, digest in contract['sources'].items():
        if hashlib.sha256((Path('/workspace')/relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen extraction source changed; refusing to mix cache versions')
    for filename, key in [('cam_param.json', 'calibration_sha256'), ('rig.json', 'rig_sha256')]:
        data = json.loads((Path('/workspace/analysis/data_audit_2026-11-30/reference')/filename).read_text())
        if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != contract[key]:
            raise ValueError('Frozen target calibration or rig changed')
    begin = time.monotonic()
    try:
        subprocess.run([sys.executable, '/workspace/experiments/E10/extract_release.py',
                        '--output', '/cache/full', '--batch-size', '16', '--shard', str(shard),
                        '--shards', '4', '--runtime-seconds', '14400'], check=True, timeout=14580)
    finally:
        report = Path(f'/cache/full/shard_{shard}_report.json')
        history = Path('/control/overnight')/job_id/'history'/f'round_{round_number}'/report.name
        history.parent.mkdir(parents=True, exist_ok=True)
        if report.exists():
            shutil.copyfile(report, history)
        volume.commit()
        control_volume.commit()
    data = json.loads(report.read_text())
    return {'shard': shard, 'completed_clips': len(data['completed']), 'reused_clips': len(data['reused']),
            'failed_clips': len(data['failures']), 'remaining_clips': len(data['remaining']),
            'elapsed_seconds': time.monotonic()-begin}


@app.function(image=controller_image, cpu=(.25, .25), memory=(1024, 1024),
              volumes={'/cache': volume, '/control': control_volume}, timeout=50400,
              startup_timeout=300, max_containers=1, retries=0, scaledown_window=2,
              nonpreemptible=True, include_source=False, serialized=True)
def coordinate(job_id, original_function_id, smoke=False):
    import sys
    import modal
    sys.path.insert(0, '/opt/e10')
    from overnight_controller import run
    worker = modal.Function.from_name('3d-reconstruction-e10-overnight', 'extract_next')
    state_store = modal.Dict.from_name('3d-reconstruction-e10-overnight-state', create_if_missing=True)
    return run(job_id, original_function_id, worker, volume, state_store, control_volume, smoke)


@app.local_entrypoint()
def main(smoke: bool = False):
    # Use the deployed function so the job survives the local process exiting.
    job_id = f'e10-smoke-{int(time.time())}' if smoke else 'e10-full-ap-A7lM9Em2TJnJ71Z5njBt7U'
    state_store = modal.Dict.from_name('3d-reconstruction-e10-overnight-state', create_if_missing=True)
    launch_key = job_id+'/launcher'
    if not state_store.put(launch_key, {'status': 'launching'}, skip_if_exists=True):
        print(json.dumps({'already_launched': state_store[launch_key]}))
        return
    deployed = modal.Function.from_name('3d-reconstruction-e10-overnight', 'coordinate')
    call = deployed.spawn(job_id, 'fu-sGPpvvB4RJINcPbOf4vsl4', smoke)
    record = {'job_id': job_id, 'call_id': call.object_id, 'status': 'submitted', 'smoke': smoke,
              'app': '3d-reconstruction-e10-overnight', 'original_app_id': 'ap-A7lM9Em2TJnJ71Z5njBt7U'}
    state_store[launch_key] = record
    destination = HERE/'cache/overnight'
    destination.mkdir(parents=True, exist_ok=True)
    (destination/('smoke_launch.json' if smoke else 'launch.json')).write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))
