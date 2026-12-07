"""Version the E10 preparation evidence without launching any model training."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    import wandb
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    read = lambda p: json.loads(p.read_text())
    inventory = read(HERE/'results/release_inventory.json')
    benchmark = read(HERE/'results/mac_frontend_benchmark.json')
    best = min(benchmark['measurements'], key=lambda x: x['seconds_per_frame'])
    config = {'experiment': 'E10', 'stage': 'preflight_only', 'full_set_training_started': False,
              'cloud_account_connected': False, 'cloud_spend_usd': 0, 'context': 27,
              'attention': 'full_bidirectional', 'frozen_frontend': benchmark['frozen_frontend'],
              'split_policy': 'supplied_approximately_60_20_20_verify_recording_separation'}
    sources = [HERE/'PLAN.md', ROOT/'ROADMAP.md', HERE/'CLOUD_OPTIONS.md'] + sorted(HERE.glob('*.py'))
    results = sorted((HERE/'results').glob('*.json'))
    versions = {}
    with wandb.init(entity='nathanteverett', project='3d-reconstruction', group='E10',
                    job_type='preflight', name='E10-full-set-preflight', dir=str(HERE), config=config,
                    settings=wandb.Settings(disable_git=True, x_disable_stats=True, init_timeout=60)) as run:
        record = {'id': run.id, 'url': run.url, 'status': 'running', 'stage': 'preflight_only'}
        (HERE/'preflight_run.json').write_text(json.dumps(record, indent=2)+'\n')
        summary = {'release/camera_views': inventory['total_camera_views'],
                   'release/frames_from_metadata': inventory['total_frames_from_metadata'],
                   'frontend/mac_best_fps': best['frames_per_second'],
                   'frontend/mac_projected_hours': inventory['total_frames_from_metadata']*best['seconds_per_frame']/3600,
                   'frontend/benchmark_batch_size': best['batch_size'],
                   'training/started': False, 'cloud/spend_usd': 0,
                   'preflight/next_dependency': 'Cloud account access and representative CUDA benchmark'}
        run.summary.update(summary)
        run.log(summary)
        for name, kind, files in [('e10-preflight-plan', 'plan', sources),
                                  ('e10-preflight-results', 'preflight-results', results)]:
            item = wandb.Artifact(name, type=kind)
            for path in files:
                item.add_file(str(path), name=str(path.relative_to(ROOT)))
            saved = run.log_artifact(item)
            saved.wait(timeout=60)
            versions[name] = saved.qualified_name
        record.update(status='completed', artifacts=versions, summary=summary)
    remote = wandb.Api(timeout=30).run(f'nathanteverett/3d-reconstruction/{record["id"]}')
    assert remote.state == 'finished', remote.state
    record['wandb_state_verified'] = remote.state
    (HERE/'preflight_run.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
