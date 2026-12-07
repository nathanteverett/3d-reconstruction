"""Publish aggregate GPU timing and exact source versions; exclude all pose/video data."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    import wandb
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    result = json.loads((HERE / 'results/modal_l4_frontend_benchmark.json').read_text())
    frames = json.loads((HERE / 'results/release_inventory.json').read_text())['total_frames_from_metadata']
    with wandb.init(entity='nathanteverett', project='3d-reconstruction', group='E10',
                    job_type='frontend-benchmark', name='E10-Modal-L4-frontend', dir=str(HERE),
                    config={'gpu': result['gpu'], 'frozen_frontend': result['frozen_frontend'],
                            'source_sha256': result['source_sha256'], 'precision': 'float32',
                            'packages': result['packages'], 'training_started': False},
                    settings=wandb.Settings(disable_git=True, x_disable_stats=True, init_timeout=60)) as run:
        record = {'id': run.id, 'url': run.url, 'status': 'running'}
        (HERE / 'cloud_benchmark_run.json').write_text(json.dumps(record, indent=2) + '\n')
        rows = []
        fastest = []
        for clip, data in result['results'].items():
            best = min(data['measurements'], key=lambda m: m['seconds_per_frame'])
            fastest.append(best['seconds_per_frame'])
            run.summary[f'frontend/{clip}/best_fps'] = best['frames_per_second']
            run.summary[f'frontend/{clip}/best_batch'] = best['batch_size']
            for m in data['measurements']:
                rows.append([clip, m['batch_size'], m['timed_frames'], m['frames_per_second'],
                             m['sampled_memory_mb']])
        run.log({'frontend/batches': wandb.Table(columns=['clip', 'batch', 'timed_frames', 'fps',
                                                         'sampled_reserved_memory_mb'], data=rows)})
        run.summary.update({'cloud/function_elapsed_seconds': result['function_elapsed_seconds'],
                            'cloud/function_compute_cost_estimate_usd': result['function_compute_cost_estimate_usd'],
                            'cloud/modal_app_id': result['modal_app_id'],
                            'projection/full_set_hours_fastest_sample': frames * min(fastest) / 3600,
                            'projection/full_set_hours_slowest_sample': frames * max(fastest) / 3600,
                            'projection/excludes_download_decode_setup': True, 'training/started': False})
        paths = [HERE/'results/modal_l4_frontend_benchmark.json', HERE/'results/modal_setup_attempts.json',
                 HERE/'PLAN.md', HERE/'record_cloud_benchmark.py']
        paths += [ROOT / p for p in result['source_sha256']]
        artifact = wandb.Artifact('e10-cloud-frontend-benchmark', type='benchmark')
        for path in paths:
            artifact.add_file(str(path), name=str(path.relative_to(ROOT)))
        saved = run.log_artifact(artifact)
        saved.wait(timeout=60)
        record.update(status='completed', artifact=saved.qualified_name)
    record['wandb_state_verified'] = wandb.Api(timeout=30).run(f'nathanteverett/3d-reconstruction/{record["id"]}').state
    (HERE / 'cloud_benchmark_run.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
