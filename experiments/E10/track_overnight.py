"""Optional live W&B mirror on the Mac; the cloud job never depends on it."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    import wandb
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    launch = json.loads((HERE/'cache/overnight/launch.json').read_text())
    env = {**os.environ, 'MODAL_PROFILE': '3d-reconstruction'}
    pull = [str(ROOT/'.cache/cloud-tools/bin/python'), str(HERE/'pull_overnight.py')]
    with wandb.init(entity='nathanteverett', project='3d-reconstruction', group='E10',
                    job_type='extraction-monitor', name='E10-overnight-progress', dir=str(HERE),
                    config={**launch, 'training_started': False, 'credential_stays_local': True},
                    settings=wandb.Settings(disable_git=True, x_disable_stats=True, init_timeout=60)) as run:
        record = {'id': run.id, 'url': run.url, 'status': 'monitoring', 'cloud_job_id': launch['job_id']}
        (HERE/'overnight_run.json').write_text(json.dumps(record, indent=2)+'\n')
        source = wandb.Artifact('e10-overnight-plan-source', type='plan-and-source')
        for p in [HERE/'PLAN.md', ROOT/'ROADMAP.md', HERE/'modal_overnight.py', HERE/'overnight_controller.py',
                  HERE/'continuation_policy.py', HERE/'pull_overnight.py', HERE/'track_overnight.py',
                  ROOT/'tests/test_e10_continuation.py']:
            source.add_file(str(p), name=str(p.relative_to(ROOT)))
        saved = run.log_artifact(source)
        saved.wait(timeout=60)
        record['artifact'] = saved.qualified_name
        (HERE/'overnight_run.json').write_text(json.dumps(record, indent=2)+'\n')
        for _ in range(14*60):
            try:
                result = subprocess.run(pull, env=env, capture_output=True, text=True, timeout=55, check=True)
                state = json.loads(result.stdout)
            except (subprocess.SubprocessError, ValueError):
                print('Cloud progress temporarily unavailable; the job is independent of this monitor.', flush=True)
                time.sleep(60)
                continue
            run.summary['continuation/phase'] = state['phase']
            coverage = state.get('coverage', {})
            if coverage:
                run.log({f'extraction/{k}': v for k, v in coverage.items()})
                run.log({'extraction/fraction_of_release_frames': coverage['completed_frames']/coverage['expected_frames']})
            print(json.dumps({'phase': state['phase'], **coverage}), flush=True)
            if state['phase'] in ['complete', 'needs_review', 'error']:
                record['status'] = state['phase']
                run.summary['extraction/verified_complete'] = state['phase'] == 'complete'
                run.summary['training/started'] = False
                result = subprocess.run(pull+['--records'], env=env, capture_output=True, text=True, check=True, timeout=180)
                state = json.loads(result.stdout)
                subprocess.run([str(ROOT/'.venv/bin/wandb'), 'sync', '--yes', state['local_offline_dir']],
                               env=env, check=True, timeout=180)
                record['cloud_offline_run_synced'] = state['wandb_id']
                snapshot = wandb.Artifact('e10-overnight-executed-source', type='code')
                local = HERE/'cache/overnight'/launch['job_id']/'source'
                for p in local.iterdir():
                    snapshot.add_file(str(p), name=p.name)
                run.log_artifact(snapshot).wait(timeout=60)
                break
            time.sleep(60)
        else:
            record['status'] = 'monitor_window_ended'
    (HERE/'overnight_run.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
