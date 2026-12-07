"""Track this active extraction in W&B; this is not a scheduled automation."""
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
    run_path = HERE/'cache/full_extraction/run.json'
    execution = json.loads(run_path.read_text())
    with wandb.init(entity='nathanteverett', project='3d-reconstruction', group='E10', job_type='extraction',
                    name='E10-full-release-frozen-2D-extraction', dir=str(HERE),
                    config={**execution, 'gpu': 'L4', 'batch_size': 16, 'cpu_preprocessing_workers': 4,
                            'augmentation': 'none', 'precision': 'float32', 'training_started': False},
                    settings=wandb.Settings(disable_git=True, x_disable_stats=True, init_timeout=60)) as run:
        record = {'id': run.id, 'url': run.url, 'modal_app_id': execution['modal_app_id'], 'status': 'running'}
        (HERE/'extraction_run.json').write_text(json.dumps(record, indent=2)+'\n')
        artifact = wandb.Artifact('e10-extraction-plan-source', type='plan-and-source')
        sources = list(HERE.glob('*.py')) + [HERE/'PLAN.md', ROOT/'ROADMAP.md',
                  ROOT/'experiments/E01/prepare.py', ROOT/'experiments/E01/common.py',
                  ROOT/'experiments/E01/frontend_versions.json']
        for path in sources:
            artifact.add_file(str(path), name=str(path.relative_to(ROOT)))
        saved = run.log_artifact(artifact)
        saved.wait(timeout=60)
        record['artifact'] = saved.qualified_name
        (HERE/'extraction_run.json').write_text(json.dumps(record, indent=2)+'\n')
        checks = wandb.Artifact('e10-cloud-pipeline-checks', type='benchmark-and-verification')
        for name in ['modal_l4_profile.json', 'modal_l4_parallel_preprocessing.json',
                     'preprocessing_equality_check.json', 'target_geometry_check.json',
                     'extraction_pilot_check.json', 'modal_setup_attempts.json']:
            path = HERE/'results'/name
            checks.add_file(str(path), name=str(path.relative_to(ROOT)))
        check_artifact = run.log_artifact(checks)
        check_artifact.wait(timeout=60)
        record['verification_artifact'] = check_artifact.qualified_name
        run.summary['training/started'] = False
        started = time.monotonic()
        latest = {}
        while time.monotonic()-started < 4.3*3600:
            result = subprocess.run([str(ROOT/'.cache/cloud-tools/bin/python'), str(HERE/'pull_progress.py')],
                capture_output=True, text=True, timeout=55, env={**os.environ, 'MODAL_PROFILE': '3d-reconstruction'})
            if result.returncode == 0:
                latest = json.loads(result.stdout)
                metrics = {f'extraction/{key}': value for key, value in latest.items()}
                metrics['extraction/fraction_of_release_frames'] = latest['frames_completed']/1277221
                metrics['cloud/active_worker_compute_estimate_usd'] = latest['worker_elapsed_seconds_sum']*1.115712/3600
                run.log(metrics)
                print(json.dumps(latest), flush=True)
            else:
                print('Progress report temporarily unavailable; extraction continues independently.', flush=True)
            execution = json.loads(run_path.read_text())
            if execution['status'] == 'completed':
                break
            time.sleep(60)
        status = 'tranche_completed' if execution['status'] == 'completed' else 'tracking_window_ended'
        run.summary['extraction/stage_status'] = status
        record.update(status=status, latest=latest)
    (HERE/'extraction_run.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
