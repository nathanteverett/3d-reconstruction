"""Read the cloud job and optionally download only its offline logs/source snapshots."""
import argparse
import json
from pathlib import Path
import modal
from modal.volume import FileEntryType

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--records', action='store_true')
args = parser.parse_args()
launch = json.loads((HERE/'cache/overnight'/('smoke_launch.json' if args.smoke else 'launch.json')).read_text())
store = modal.Dict.from_name('3d-reconstruction-e10-overnight-state')
try:
    state = store[launch['job_id']]
except KeyError:
    state = {**launch, 'phase': 'queued'}
local = HERE/'cache/overnight'/launch['job_id']
local.mkdir(parents=True, exist_ok=True)
volume = modal.Volume.from_name('3d-reconstruction-e10-control')
if args.records:
    if state['phase'] not in ['complete', 'needs_review', 'error']:
        raise RuntimeError('Only download finished offline logs for synchronization')
    paths = [state['source_snapshot_dir'], state['wandb_offline_dir']]
    for remote in paths:
        relative = Path(remote).relative_to('/control/overnight'/Path(launch['job_id']))
        volume_path = '/overnight/'+launch['job_id']+'/'+relative.as_posix()
        for entry in volume.listdir(volume_path, recursive=True):
            if entry.type != FileEntryType.FILE:
                continue
            entry_relative = Path('/'+entry.path.lstrip('/')).relative_to('/overnight'/Path(launch['job_id']))
            destination = local/entry_relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('wb') as stream:
                volume.read_file_into_fileobj(entry.path, stream)
    state['local_offline_dir'] = str(local/Path(state['wandb_offline_dir']).relative_to('/control/overnight'/Path(launch['job_id'])))
(local/'status.json').write_text(json.dumps(state, indent=2)+'\n')
print(json.dumps(state))
