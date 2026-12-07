"""Private, resumable E10 extraction with explicit time and concurrency bounds."""
import json
import sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from modal_frontend import image

FILES = ['experiments/E10/extract_release.py', 'experiments/E10/preprocess_parallel.py',
         'experiments/E10/target_geometry.py', 'analysis/data_audit_2026-11-30/fetch_samples.py',
         'analysis/data_audit_2026-11-30/reference/cam_param.json',
         'analysis/data_audit_2026-11-30/reference/rig.json']
for relative in FILES:
    image = image.add_local_file(ROOT/relative, '/workspace/'+relative)
volume = modal.Volume.from_name('3d-reconstruction-e10-cache', create_if_missing=True, version=2)
app = modal.App('3d-reconstruction-e10-extraction')


@app.function(image=image, gpu='L4', cpu=(4, 4), memory=(16384, 16384),
              volumes={'/cache': volume}, timeout=14700, startup_timeout=300,
              max_containers=4, retries=0, scaledown_window=2,
              include_source=False, serialized=True)
def extract(shard, shards, pilot, runtime_seconds):
    import json
    import subprocess
    import sys
    from pathlib import Path
    destination = '/cache/pilot' if pilot else '/cache/full'
    command = [sys.executable, '/workspace/experiments/E10/extract_release.py', '--output', destination,
               '--batch-size', '16', '--shard', str(shard), '--shards', str(shards),
               '--runtime-seconds', str(runtime_seconds)]
    if pilot:
        command += ['--only', 'data/train_set/S1/Axel_10_cam_1.mp4',
                    'data/train_set/S3/Running_0_cam_2.mp4', 'data/train_set/S5/Discus_10_cam_1.mp4']
    try:
        subprocess.run(command, check=True, timeout=runtime_seconds+180)
    finally:
        volume.commit()
    report = json.loads((Path(destination)/f'shard_{shard}_report.json').read_text())
    # Return only operational aggregates; detailed manifests and arrays remain private.
    return {'shard': shard, 'selected_clips': report['selected_clips'],
            'completed_clips': len(report['completed']), 'reused_clips': len(report['reused']),
            'failed_clips': len(report['failures']), 'remaining_clips': len(report['remaining']),
            'completed_frames': sum(r['frames'] for r in report['completed']),
            'elapsed_seconds': report['elapsed_seconds'], 'contract_sha256': report['contract_sha256'],
            'failures': report['failures']}


@app.local_entrypoint()
def main(full: bool = False, workers: int = 1, minutes: int = 15):
    if not 1 <= workers <= 4 or not 1 <= minutes <= 240 or (not full and workers != 1):
        raise ValueError('Bounds: 1–4 workers, 1–240 minutes each; pilot uses one worker')
    destination = HERE/'cache'/('full_extraction' if full else 'extraction_pilot')
    destination.mkdir(parents=True, exist_ok=True)
    record = {'modal_app_id': app.app_id, 'full_release': full, 'workers': workers,
              'minutes_per_worker': minutes, 'status': 'running', 'training_started': False}
    (destination/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    results = list(extract.starmap([(i, workers, not full, minutes*60) for i in range(workers)]))
    record.update(status='completed', results=results)
    (destination/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))
