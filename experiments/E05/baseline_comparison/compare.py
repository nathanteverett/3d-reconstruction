"""Aggregate existing validation results; no inference, training or test use."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'ROADMAP.md').exists())
PATHS={'E02':ROOT/'experiments/E02/runs/ba9b8d61',
       'E04':ROOT/'experiments/E04/runs/2a69d9a3',
       'E05':ROOT/'experiments/E05/runs/7454f0c0'}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def build():
    older=read(PATHS['E04']/'comparison.json');newer=read(PATHS['E05']/'comparison.json')
    if (older['clips'],older['frames'])!=(newer['clips'],newer['frames']):raise ValueError('Unequal validation coverage')
    configs={k:read(p/'config.json') for k,p in PATHS.items()}
    shared=['split_manifest_sha256','file_index_sha256','prepared_contract_sha256','context','evaluation_stitching']
    for key in shared:
        if len({c[key] for c in configs.values()})!=1:raise ValueError('Incomparable input/evaluation contract: '+key)
    for name in ['E04','E05']:
        actual=sha(PATHS[name]/'comparison.json')
        if actual!=read(PATHS[name]/'comparison_verification.json')['comparison_sha256']:raise ValueError('Changed recorded comparison')
    metrics={'E02':older['overall']['baseline_original'],
             'E04':newer['overall']['e04_original'],'E05':newer['overall']['velocity_original']}
    families=[('position_mm','Position','mm'),('velocity_mm_s','Velocity','mm/s')]
    statistics=[('coordinate_rmse','coordinate RMSE'),('mean_joint_error','mean joint error'),
                ('joint_error_sd','error SD'),('p95','error P95'),('p99','error P99')]
    rows=[]
    for family,label,unit in families:
        if len({m[family]['observations'] for m in metrics.values()})!=1:raise ValueError('Different valid-label denominators')
        for key,description in statistics:
            # E04 bridges the two saved evaluations. Tiny arithmetic precision
            # differences in velocity calculations must stay below 0.001 mm/s.
            if abs(older['overall']['augmented_original'][family][key]-metrics['E04'][family][key])>1e-3:
                raise ValueError('E04 bridge does not reproduce')
            values={name:m[family][key] for name,m in metrics.items()}
            rows.append({'metric':label+' '+description,'unit':unit,**values,
                'E05_minus_E02':values['E05']-values['E02'],
                'E05_change_vs_E02_percent':100*(values['E05']/values['E02']-1),
                'observations':metrics['E02'][family]['observations']})
    result={'split':'original supplied validation','input_condition':'original unfiltered frozen 2D detections',
        'clips':newer['clips'],'frames':newer['frames'],'rows':rows,
        'selected_epochs':{'E02':5,'E04':5,'E05':3},'trained_epochs_each':5,
        'shared_contract':{k:configs['E05'][k] for k in shared},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [PATHS['E04']/'comparison.json',PATHS['E05']/'comparison.json']},
        'definitions':{'coordinate_rmse':'sqrt(mean(squared Euclidean joint error)/3)',
          'sd':'Population SD of Euclidean joint-error magnitudes; not output jitter.',
          'velocity':'Adjacent valid frames at native FPS; no cross-clip pairs.',
          'confounding':'E02 versus E05 changes both occlusion augmentation and velocity supervision. E04 versus E05 isolates the added objective under the matched recipe.',
          'missing_metrics':'E02 acceleration, new input-jump subsets and peak timing were not recorded. Do not infer those comparisons from E04.',
          'scope':'Existing aggregates only. No new inference, training, test evaluation or experiment number. One seed; correlated frames/views.'}}
    save(HERE/'metrics.json',result)
    lines=['# E02 / E04 / E05 — original-input validation','',
      f"Same {result['clips']:,} clips / {result['frames']:,} frames, detected 2D inputs, joint coverage and stitching. Each model trained five epochs; selected checkpoints: E02=5, E04=5, E05=3.",'',
      '| Metric | Unit | E02 | E04 | E05 | E05 vs E02 |','| --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:lines.append(f"| {r['metric']} | {r['unit']} | {r['E02']:.2f} | {r['E04']:.2f} | {r['E05']:.2f} | {r['E05_change_vs_E02_percent']:+.2f}% |")
    lines+=['','E05 versus E02: position RMSE is 0.85 mm worse (+1.69%), velocity RMSE 8.82% lower, velocity-error SD 7.04% lower and velocity P99 25.46% lower. Most position metrics worsen slightly; position P99 improves 0.63%.',
      '',result['definitions']['confounding'],'',result['definitions']['sd'],
      '',result['definitions']['missing_metrics'],'',result['definitions']['scope'],
      '\n[Exact metrics and provenance](metrics.json)']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


def publish(result):
    if (HERE/'wandb_run.json').exists():raise ValueError('This report already has a W&B record; inspect before republishing')
    import wandb
    cfg=read(PATHS['E05']/'config.json');os.environ['WANDB_BASE_URL']=cfg['wandb_base_url']
    columns=['metric','unit','E02','E04','E05','E05_minus_E02','E05_change_vs_E02_percent','observations']
    with wandb.init(entity=cfg['wandb_entity'],project=cfg['wandb_project'],group='E05',
          id=uuid.uuid4().hex[:8],name='E05 — saved E02/E04/E05 validation table',job_type='aggregate-comparison',
          dir=str(HERE),config={'scope':'Existing saved metrics only','test_used':False,
          'source_sha256':result['source_sha256']},settings=wandb.Settings(disable_git=True)) as run:
        for artifact in ['e04-image-occlusion-results:v0','e05-velocity-results:v0']:
            run.use_artifact(cfg['wandb_entity']+'/'+cfg['wandb_project']+'/'+artifact)
        table=wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in result['rows']])
        run.log({'validation_comparison':table})
        package=wandb.Artifact('e05-e02-validation-comparison',type='evaluation-summary')
        for name in ['compare.py','metrics.json','REPORT.md']:package.add_file(str(HERE/name),name=name)
        package.add(table,'validation_comparison')
        artifact=run.log_artifact(package);artifact.wait(timeout=90)
        record={'id':run.id,'url':run.url,'artifact':artifact.qualified_name,'status':'completed','new_experiment_number':False}
        run.summary.update(record);save(HERE/'wandb_run.json',record)
        print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    result=build()
    if args.publish:publish(result)
    else:print(json.dumps(result,indent=2))
