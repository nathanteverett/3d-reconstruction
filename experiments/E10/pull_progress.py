"""Fetch private extraction reports; print only operational aggregates."""
import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
destination = HERE/'cache/full_extraction/progress'
destination.mkdir(parents=True, exist_ok=True)
volume = modal.Volume.from_name('3d-reconstruction-e10-cache')
totals = {'clips_completed': 0, 'clips_failed': 0, 'clips_reused': 0, 'frames_completed': 0,
          'workers_reporting': 0, 'worker_elapsed_seconds_sum': 0.0}
for shard in range(4):
    try:
        report = json.loads(b''.join(volume.read_file(f'/full/shard_{shard}_report.json')))
    except FileNotFoundError:
        continue
    (destination/f'shard_{shard}.json').write_text(json.dumps(report)+'\n')
    totals['workers_reporting'] += 1
    totals['clips_completed'] += len(report['completed'])
    totals['clips_failed'] += len(report['failures'])
    totals['clips_reused'] += len(report['reused'])
    totals['frames_completed'] += sum(r['frames'] for r in report['completed'])
    totals['worker_elapsed_seconds_sum'] += report.get('elapsed_seconds', 0)
print(json.dumps(totals))
