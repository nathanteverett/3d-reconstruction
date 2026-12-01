"""Recover only W&B finalization after a completed, locally verified training run."""
import os
import sys
from common import ROOT, HERE, read, save, sha256


def finish_metadata(run_id):
    """Close completed training without retrying stalled checkpoint uploads."""
    out = HERE / 'runs' / run_id
    result, config = read(out/'metrics.json'), read(out/'config.json')
    verification = read(out/'verification.json')
    assert result['updates'] == config['max_updates'] == 5000
    assert verification['checkpoint_reload_max_abs_difference_m'] == 0
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    import wandb
    note = ('Training and checkpoint verification completed. Metrics, comparison report, and small '
            'result files reached W&B. Model checkpoint and detailed history file uploads stalled; '
            'verified local copies retained. Artifact registry outputs remain uncommitted.')
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], id=run_id,
                    resume='must', mode='online', dir=str(HERE),
                    settings=wandb.Settings(disable_git=True, init_timeout=60, x_disable_stats=True)) as run:
        run.summary.update({'logging/output_storage': note,
                            'logging/checkpoint_uploaded': False,
                            'logging/checkpoint_sha256': sha256(out/'model.pt'),
                            'logging/recovery_note': note,
                            'logging/artifact_registry_status': 'output_upload_stalled',
                            'training/completed_updates': 5000})
        run.notes = note
    remote = wandb.Api(timeout=30).run(f"{config['wandb_entity']}/{config['wandb_project']}/{run_id}")
    assert remote.state == 'finished', remote.state
    assert remote.summary['final/updates'] == 5000
    available = {f.name: f.size for f in remote.files()}
    confirmed = [p.name for p in out.iterdir() if p.is_file() and available.get(p.name) == p.stat().st_size]
    record = {'id': run_id, 'url': result['run_url'], 'status': 'completed',
              'wandb_state': remote.state, 'training_repeated_during_recovery': False,
              'output_storage': 'local_verified_checkpoint; W&B_metrics_report_and_small_result_files',
              'verified_W&B_run_files': confirmed, 'model_artifact': None, 'results_artifact': None,
              'artifact_registry_upload': 'stalled', 'checkpoint_uploaded': False,
              'checkpoint_sha256': sha256(out/'model.pt'), 'logging_note': note}
    save(out/'run.json', record)
    save(HERE/'latest_run.json', {'run_id': run_id, 'run_url': result['run_url'],
                                  'directory': str(out.relative_to(ROOT)), 'status': 'completed',
                                  'checkpoint_upload': 'stalled; verified local copy retained'})
    manifest = read(out/'output_file_manifest.json')
    manifest['artifact_registry_status'] = 'upload_stalled'
    manifest['run_file_upload_status'] = 'partial; model.pt and history.json remain local'
    manifest['verified_uploaded_files'] = confirmed
    save(out/'output_file_manifest.json', manifest)
    print(record, flush=True)


def main(run_id, run_files=False):
    for key, folder in [('WANDB_CACHE_DIR', 'wandb-cache'), ('WANDB_DATA_DIR', 'wandb-data'),
                        ('TMPDIR', 'wandb-tmp')]:
        path = ROOT / '.cache' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    import wandb
    out = HERE / 'runs' / run_id
    result = read(out / 'metrics.json')
    config = read(out / 'config.json')
    verification = read(out / 'verification.json')
    assert result['updates'] == config['max_updates'] == 5000
    assert verification['checkpoint_reload_max_abs_difference_m'] < 1e-6
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    recovery = {'reason': 'Post-training W&B Artifact.wait stalled; interrupted finalization and reconnected.',
                'training_repeated': False, 'updates': result['updates'],
                'checkpoint_verified_before_recovery': True, 'logging_sdk_version': wandb.__version__,
                'training_sdk_version': '0.31.2'}
    save(out / 'sync_recovery.json', recovery)
    output_files = [out / name for name in ['model.pt', 'config.json', 'metrics.json', 'history.json',
                    'evaluations.json', 'benchmark.json', 'input_artifacts.json', 'verification.json',
                    'comparison.json', 'comparison.png', 'sync_recovery.json']]
    save(out / 'output_file_manifest.json', {'run_id': run_id,
         'files': {p.name: sha256(p) for p in output_files},
         'artifact_registry_status': 'upload_stalled; preserving outputs as run-scoped files' if run_files else 'retrying'})
    pending = {}
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], id=run_id,
                    resume='must', mode='online', dir=str(HERE),
                    settings=wandb.Settings(disable_git=True, init_timeout=60, x_disable_stats=True,
                                           x_log_level=10)) as run:
        final = result['final']
        run.summary.update({'final/coordinate_rmse_mm': final['coordinate_rmse_mm'],
                            'final/head_coordinate_rmse_mm': final['head_coordinate_rmse_mm'],
                            'final/beats_constant_pose': result['beats_constant_pose'],
                            'final/updates': result['updates'],
                            'final/training_wall_seconds': result['training_wall_seconds_including_evaluation'],
                            'final/relative_rmse_reduction': result['relative_rmse_reduction'],
                            'cloud_spend_usd': 0, 'logging/recovered_finalization': True,
                            'logging/recovery_note': recovery['reason']})
        if run_files:
            run.summary['logging/output_storage'] = 'Verified run-scoped files; artifact registry upload stalled.'
            run.summary['logging/checkpoint_sha256'] = sha256(out / 'model.pt')
            comparison = read(out / 'comparison.json')
            run.summary.update({'comparison/baseline_run_id': comparison['baseline_id'],
                                'comparison/rmse_reduction_percent': comparison['coordinate_rmse_reduction_percent'],
                                'comparison/matched_500_update_baseline_exactly': comparison['matched_500_update_baseline_exactly'],
                                'comparison/report_url': read(out/'wandb_comparison_report.json')['report_url']})
            for path in output_files + [out/'output_file_manifest.json']:
                run.save(str(path), base_path=str(out), policy='now')
            print('Attached saved checkpoint and results as run files; no training performed.', flush=True)
        for name, kind, paths in [
            (f'e01-reconstructor-{run_id}', 'model', [out/'model.pt', out/'config.json']),
            (f'e01-results-{run_id}', 'results', [out/'metrics.json', out/'history.json', out/'evaluations.json',
                                       out/'benchmark.json', out/'input_artifacts.json', out/'sync_recovery.json'])]:
            if run_files:
                continue
            a = wandb.Artifact(name, type=kind)
            for path in paths:
                a.add_file(str(path), name=path.name)
            pending[name] = a.digest
            run.log_artifact(a)
            print(f'Queued saved {name}; no training performed.', flush=True)
        print('Finishing recovered run and flushing its outputs.', flush=True)
    remote = wandb.Api().run(f"{config['wandb_entity']}/{config['wandb_project']}/{run_id}")
    assert remote.state == 'finished', remote.state
    if run_files:
        available = {f.name: f.size for f in remote.files()}
        for path in output_files:
            assert available.get(path.name) == path.stat().st_size, (path.name, available.get(path.name))
        save(out/'run.json', {'id': run_id, 'url': result['run_url'], 'status': 'completed',
             'sync_recovered': True, 'output_storage': 'verified_W&B_run_files',
             'model_artifact': None, 'results_artifact': None, 'artifact_registry_upload': 'stalled',
             'model_run_file': 'model.pt', 'checkpoint_sha256': sha256(out/'model.pt')})
        save(HERE/'latest_run.json', {'run_id': run_id, 'run_url': result['run_url'],
             'directory': str(out.relative_to(ROOT)), 'status': 'completed'})
        print(f"Saved model and results verified in W&B run files: {result['run_url']}", flush=True)
        return
    versions = {}
    for a in remote.logged_artifacts():
        name = a.name.split(':')[0]
        if name in pending and a.digest == pending[name] and a.state == 'COMMITTED':
            versions[name] = a.qualified_name
    assert set(versions) == set(pending), versions
    save(out/'run.json', {'id': run_id, 'url': result['run_url'], 'status': 'completed',
                          'model_artifact': versions[f'e01-reconstructor-{run_id}'],
                          'results_artifact': versions[f'e01-results-{run_id}'], 'sync_recovered': True})
    save(HERE/'latest_run.json', {'run_id': run_id, 'run_url': result['run_url'],
                                  'directory': str(out.relative_to(ROOT)), 'status': 'completed'})
    print(f"Saved results synced successfully: {result['run_url']}", flush=True)


if __name__ == '__main__':
    if '--metadata-only' in sys.argv[2:]:
        finish_metadata(sys.argv[1])
    else:
        main(sys.argv[1], run_files='--run-files' in sys.argv[2:])
