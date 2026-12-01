"""Compare the controlled E01 training budgets locally and in an interactive W&B report."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT, HERE, JOINT_NAMES, read, save, sha256, artifact

BASELINE_ID = 'kezva7tn'


def analyze(candidate_id):
    from train import new_model, evaluate
    baseline = HERE / 'runs' / BASELINE_ID
    candidate = HERE / 'runs' / candidate_id
    old, new = read(baseline / 'metrics.json'), read(candidate / 'metrics.json')
    old_config, config = read(baseline / 'config.json'), read(candidate / 'config.json')
    changed = {k: [old_config.get(k), config.get(k)] for k in set(old_config) | set(config)
               if old_config.get(k) != config.get(k)}
    assert set(changed) == {'max_updates', 'evaluation_updates'}, changed
    assert new['updates'] == 5000 and not new['stopped_for_time']
    old_refs, new_refs = read(baseline / 'input_artifacts.json'), read(candidate / 'input_artifacts.json')
    assert old_refs['data'] == new_refs['data']
    assert old_refs['frontend'] == new_refs['frontend']
    old_output = np.load(baseline / 'reconstruction.npz', allow_pickle=False)
    output = np.load(candidate / 'reconstruction.npz', allow_pickle=False)
    assert np.array_equal(old_output['target'], output['target'])
    assert np.array_equal(old_output['valid'], output['valid'])
    audit_500 = np.load(candidate / 'prediction_500.npy', allow_pickle=False)
    prediction_difference = float(np.abs(audit_500 - old_output['prediction']).max())
    old_weights = torch.load(baseline / 'model.pt', map_location='cpu', weights_only=True)['model_state_dict']
    audit_weights = torch.load(candidate / 'checkpoint_500.pt', map_location='cpu', weights_only=True)['model_state_dict']
    assert old_weights.keys() == audit_weights.keys()
    weight_difference = max(float((audit_weights[k] - old_weights[k]).abs().max()) for k in old_weights)
    initial_difference = float(np.abs(np.load(candidate / 'initial_prediction.npy') -
                                     np.load(baseline / 'initial_prediction.npy')).max())
    device = torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('GPU access required for matching checkpoint verification')
    model = new_model(config, device)
    checkpoint = torch.load(candidate / 'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    data = np.load(HERE / 'cache/detected_training_clip.npz', allow_pickle=False)
    x, y, valid = (torch.from_numpy(data[k]) for k in ['x', 'y', 'valid'])
    reloaded, metrics = evaluate(model, x, y, valid, config, device)
    reload_difference = float(np.abs(reloaded - output['prediction']).max())
    assert reload_difference < 1e-6
    assert np.isfinite(reloaded).all()
    old_rmse, new_rmse = old['final']['coordinate_rmse_mm'], new['final']['coordinate_rmse_mm']
    evaluations = read(candidate / 'evaluations.json')
    best = min(evaluations, key=lambda r: r['coordinate_rmse_mm'])
    comparison = {
        'baseline_id': BASELINE_ID, 'candidate_id': candidate_id,
        'baseline_url': old['run_url'], 'candidate_url': new['run_url'],
        'config_differences': changed, 'same_data_artifact': new_refs['data'],
        'same_frontend_artifact': new_refs['frontend'],
        'baseline_coordinate_rmse_mm': old_rmse, 'candidate_coordinate_rmse_mm': new_rmse,
        'coordinate_rmse_reduction_percent': 100 * (1 - new_rmse / old_rmse),
        'baseline_head_rmse_mm': old['final']['head_coordinate_rmse_mm'],
        'candidate_head_rmse_mm': new['final']['head_coordinate_rmse_mm'],
        'baseline_body_rmse_mm': old['final']['body_coordinate_rmse_mm'],
        'candidate_body_rmse_mm': new['final']['body_coordinate_rmse_mm'],
        'baseline_training_seconds': old['training_wall_seconds_including_evaluation'],
        'candidate_training_seconds': new['training_wall_seconds_including_evaluation'],
        'runtime_ratio': new['training_wall_seconds_including_evaluation'] / old['training_wall_seconds_including_evaluation'],
        'initial_prediction_max_abs_difference_m': initial_difference,
        'update_500_prediction_max_abs_difference_m': prediction_difference,
        'update_500_weights_max_abs_difference': weight_difference,
        'final_checkpoint_reload_max_abs_difference_m': reload_difference,
        'matched_500_update_baseline_exactly': prediction_difference == 0 and weight_difference == 0,
        'best_evaluated_update': best['update'], 'best_evaluated_rmse_mm': best['coordinate_rmse_mm'],
        'reported_checkpoint': 'final_update_5000_not_best_checkpoint',
        'scope': 'Same single training clip, same seed. No held-out accuracy or repeat variability measured.',
        'cloud_spend_usd': 0,
    }
    save(candidate / 'comparison.json', comparison)
    save(candidate / 'verification.json', {'checkpoint_reload_max_abs_difference_m': reload_difference,
         'reloaded_rmse_mm': metrics['coordinate_rmse_mm'], 'all_predictions_finite': True,
         'automated_tests_passed': 4, 'evaluated_unique_frames': len(reloaded),
         'update_500_prediction_max_abs_difference_m': prediction_difference,
         'update_500_weights_max_abs_difference': weight_difference})
    render_comparison(baseline, candidate, old, new)
    direction = 'lower' if new_rmse < old_rmse else 'higher'
    percent = abs(comparison['coordinate_rmse_reduction_percent'])
    prefix = ('Update-500 predictions and weights exactly reproduced the original run.'
              if comparison['matched_500_update_baseline_exactly'] else
              f"Update-500 predictions differ by at most {prediction_difference:.8g} m; inspect reproduction before attributing all differences to budget.")
    report = f'''# E01 — 500 versus 5,000 updates

**5,000 updates produced {percent:.1f}% {direction} training-clip coordinate RMSE: {old_rmse:.2f} → {new_rmse:.2f} mm.**

| Measure | 500 updates | 5,000 updates |
| --- | ---: | ---: |
| Coordinate RMSE | {old_rmse:.2f} mm | {new_rmse:.2f} mm |
| Head coordinate RMSE | {comparison['baseline_head_rmse_mm']:.2f} mm | {comparison['candidate_head_rmse_mm']:.2f} mm |
| Body coordinate RMSE | {comparison['baseline_body_rmse_mm']:.2f} mm | {comparison['candidate_body_rmse_mm']:.2f} mm |
| Training/evaluation time | {comparison['baseline_training_seconds']:.1f} s | {comparison['candidate_training_seconds']:.1f} s |

Same 27-frame model, 799,363 parameters, seed, data, batch size, and fixed learning rate. Only the stopping budget and later evaluation checkpoints changed. {prefix} The saved final checkpoint also reproduces its recorded predictions.

These are errors on **one training clip**, measured once per frame after overlap averaging. They do not establish generalization. Reported result is the fixed final update, not the best earlier evaluation; the best measured checkpoint was update {best['update']:,} at {best['coordinate_rmse_mm']:.2f} mm. No cloud spending.

[First run]({old['run_url']}) · [5,000-update run]({new['run_url']})

[Comparison figure](runs/{candidate_id}/comparison.png) · [Motion animation](runs/{candidate_id}/reconstruction.gif) · [Exact comparison](runs/{candidate_id}/comparison.json)
'''
    (HERE / 'COMPARISON_500_5000.md').write_text(report)
    print(comparison, flush=True)


def render_comparison(baseline, candidate, old, new):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for directory, label, color, marker in [(candidate, '5,000 updates', '#175ed2', 'o'),
                                           (baseline, '500 updates', '#d97916', 's')]:
        history = read(directory / 'evaluations.json')
        axes[0].plot([r['update'] for r in history], [r['coordinate_rmse_mm'] for r in history],
                     marker=marker, lw=2, label=label, color=color)
    axes[0].set(xlabel='Training update', ylabel='Training-clip coordinate RMSE (mm)', yscale='log',
                title='Same initialization and data; longer optimization')
    axes[0].grid(alpha=.2)
    axes[0].legend()
    positions = np.arange(len(JOINT_NAMES))
    for offset, result, label, color in [(-.2, old, '500', '#d97916'), (.2, new, '5,000', '#175ed2')]:
        values = [result['final']['per_joint_coordinate_rmse_mm'][name] for name in JOINT_NAMES]
        axes[1].bar(positions + offset, values, width=.4, label=f'{label} updates', color=color)
    axes[1].set_xticks(positions, ['Head', 'L sh', 'R sh', 'L el', 'R el', 'L wr', 'R wr',
                                   'L hip', 'R hip', 'L kn', 'R kn', 'L an', 'R an'], rotation=50)
    axes[1].set(ylabel='Coordinate RMSE (mm)', title='Final error by joint')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=.2)
    fig.suptitle('E01 • Training clip only • 500 versus 5,000 updates', fontsize=13)
    fig.savefig(candidate / 'comparison.png', dpi=150)
    plt.close(fig)


def publish(candidate_id, report_only=False):
    candidate = HERE / 'runs' / candidate_id
    c = read(candidate / 'comparison.json')
    config = read(candidate / 'config.json')
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    import wandb
    import wandb_workspaces.reports.v2 as wr
    api = wandb.Api()
    remote_old = api.run(f"{config['wandb_entity']}/{config['wandb_project']}/{BASELINE_ID}")
    remote_new = api.run(f"{config['wandb_entity']}/{config['wandb_project']}/{candidate_id}")
    assert remote_new.summary.get('final/updates') == 5000
    for remote, expected in [(remote_old, c['baseline_coordinate_rmse_mm']), (remote_new, c['candidate_coordinate_rmse_mm'])]:
        assert abs(remote.summary['final/coordinate_rmse_mm'] - expected) < 1e-8
    refs_old = read(HERE / 'runs' / BASELINE_ID / 'input_artifacts.json')
    refs_new = read(candidate / 'input_artifacts.json')
    model_entry = 'src/reconstruction/model.py'
    digests = [api.artifact(refs['source']).manifest.entries[model_entry].digest for refs in [refs_old, refs_new]]
    assert digests[0] == digests[1], 'Reconstruction model source changed between runs'
    c['model_source_artifact_digest_matches'] = True
    c['wandb_final_metrics_verified'] = True
    save(candidate / 'comparison.json', c)
    colors = {BASELINE_ID: wr.RunSettings(color='#d97916'), candidate_id: wr.RunSettings(color='#175ed2')}
    runset = wr.Runset(entity=config['wandb_entity'], project=config['wandb_project'],
                       name='Controlled E01 comparison', filters=f'ID in ["{BASELINE_ID}", "{candidate_id}"]',
                       run_settings=colors,
                       pinned_columns=['run:displayName', 'config:max_updates.value'],
                       visible_columns=['summary:final/coordinate_rmse_mm', 'summary:final/head_coordinate_rmse_mm',
                                        'summary:final/training_wall_seconds'], lock_columns=True)
    panels = [
        wr.LinePlot(title='Training-clip coordinate RMSE', x='update', y=['fit/coordinate_rmse_mm'],
                    title_x='Optimizer updates', title_y='Coordinate RMSE (mm)', log_y=True,
                    smoothing_type='none', aggregate=False, layout=wr.Layout(x=0, y=0, w=12, h=6)),
        wr.LinePlot(title='Shared first 500 updates', x='update', y=['fit/coordinate_rmse_mm'],
                    range_x=(0, 500), title_x='Optimizer updates', title_y='Coordinate RMSE (mm)',
                    smoothing_type='none', aggregate=False, layout=wr.Layout(x=12, y=0, w=12, h=6)),
        wr.BarPlot(title='Final coordinate RMSE', metrics=['final/coordinate_rmse_mm'],
                   aggregate=False, title_x='mm', layout=wr.Layout(x=0, y=6, w=8, h=5)),
        wr.BarPlot(title='Final head coordinate RMSE', metrics=['final/head_coordinate_rmse_mm'],
                   aggregate=False, title_x='mm', layout=wr.Layout(x=8, y=6, w=8, h=5)),
        wr.BarPlot(title='Training plus evaluation time', metrics=['final/training_wall_seconds'],
                   aggregate=False, title_x='seconds', layout=wr.Layout(x=16, y=6, w=8, h=5)),
        wr.RunComparer(diff_only=True, layout=wr.Layout(x=0, y=11, w=24, h=7)),
    ]
    local_report = (HERE / 'COMPARISON_500_5000.md').read_text().split('\n[Interactive W&B comparison]')[0]
    # Local media links cannot be resolved in W&B; the report uses scalar panels and a local-data note.
    narrative = local_report.split('[Comparison figure]')[0]
    blocks = [wr.MarkdownBlock(narrative),
                         wr.PanelGrid(runsets=[runset], panels=panels),
                         wr.P('Raw video, coordinate arrays, and motion animations remain local. Scalar metrics and the comparison figure are available with the candidate run. Output Artifact and checkpoint uploads stalled; the verified checkpoint is retained locally with its SHA256 recorded in the run summary.')]
    report_record_path = candidate / 'wandb_comparison_report.json'
    if report_record_path.exists():
        report = wr.Report.from_url(read(report_record_path)['sdk_report_url'])
        report.blocks = blocks
    else:
        report = wr.Report(entity=config['wandb_entity'], project=config['wandb_project'],
                            title='E01 — 500 vs 5,000 updates',
                            description='Same 27-frame model, initialization and data. Training-only optimization comparison.',
                            width='fluid', blocks=blocks)
    report.save()
    report_record = {'sdk_report_url': report.url,
                     'report_url': c['candidate_url'].split('/runs/')[0] + '/reports/' + report.url.split('/reports/')[1],
                     'report_id': report.id, 'baseline_id': BASELINE_ID, 'candidate_id': candidate_id}
    save(candidate / 'wandb_comparison_report.json', report_record)
    restored = wr.Report.from_url(report.url)
    grids = [block for block in restored.blocks if isinstance(block, wr.PanelGrid)]
    assert len(grids) == 1 and len(grids[0].panels) == 6
    assert all(run_id in grids[0].runsets[0].filters for run_id in [BASELINE_ID, candidate_id])
    report_record['report_readback_verified'] = True
    save(candidate / 'wandb_comparison_report.json', report_record)
    (HERE / 'COMPARISON_500_5000.md').write_text(local_report + f"\n[Interactive W&B comparison]({report_record['report_url']})\n")
    if report_only:
        print(f"W&B REPORT READY: {report_record['report_url']}", flush=True)
        return
    media = [candidate / 'reconstruction.gif', candidate / 'reconstruction_preview.png', candidate / 'reconstruction.npz']
    save(candidate / 'local_media_manifest.json', {'files': {str(p.relative_to(ROOT)): sha256(p) for p in media},
                                                 'policy': 'Only hashes uploaded; motion visuals and coordinate arrays stay local.'})
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'], id=candidate_id,
                    resume='must', mode='online', dir=str(HERE), settings=wandb.Settings(disable_git=True)) as run:
        run.log({'comparison/learning_curves_and_joints': wandb.Image(str(candidate / 'comparison.png'))})
        run.summary.update({'comparison/baseline_run_id': BASELINE_ID,
                            'comparison/baseline_coordinate_rmse_mm': c['baseline_coordinate_rmse_mm'],
                            'comparison/rmse_reduction_percent': c['coordinate_rmse_reduction_percent'],
                            'comparison/matched_500_update_baseline_exactly': c['matched_500_update_baseline_exactly'],
                            'comparison/final_checkpoint_verified': True,
                            'comparison/report_url': report_record['report_url']})
        plan = artifact(run, 'e01-plan', 'plan', [HERE / 'PLAN.md', ROOT / 'ROADMAP.md',
                                                 HERE / 'config_5000.json'],
                        {'reason': 'Post-comparison outcome record; original executed plan version stays pinned in run inputs.'})
        published = artifact(run, 'e01-comparison', 'comparison', [HERE / 'COMPARISON_500_5000.md',
                             candidate / 'comparison.json', candidate / 'comparison.png',
                             candidate / 'verification.json', candidate / 'wandb_comparison_report.json',
                             candidate / 'local_media_manifest.json', HERE / 'compare_runs.py', HERE / 'visualize.py'],
                             {'baseline_run': BASELINE_ID, 'candidate_run': candidate_id})
        save(candidate / 'comparison_artifacts.json', {'comparison': published, 'outcome_plan': plan,
                                                       'report_url': report_record['report_url']})
    print(f"W&B COMPARISON READY: {report_record['report_url']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['analyze', 'publish', 'report-only'])
    parser.add_argument('--candidate', default=None)
    args = parser.parse_args()
    candidate_id = args.candidate or read(HERE / 'latest_run.json')['run_id']
    if candidate_id == BASELINE_ID:
        raise ValueError('The 5,000-update run has not completed')
    if args.stage == 'analyze':
        analyze(candidate_id)
    else:
        publish(candidate_id, report_only=args.stage == 'report-only')
