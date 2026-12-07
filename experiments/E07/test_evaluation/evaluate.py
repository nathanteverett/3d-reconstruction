"""Frozen E07 test evaluation on the identical E08 clips, with resumable inference."""
import base64
from collections import defaultdict
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
E07 = HERE.parent
ROOT = E07.parents[1]
BASE = ROOT/'experiments/E02'
OUT = E07/'cache/test_evaluation'
SOURCE = E07/'runs/0f104d29'
CHECKPOINT = SOURCE/'best.pt'
REFERENCE = ROOT/'experiments/E08/test_evaluation/results'
REFERENCE_CACHE = ROOT/'experiments/E08/cache/test_evaluation'
REFERENCE_SHA256 = 'ddde86c0194ba2ed17f0dd78cca540639e5563727419804ab4d500c014994564'
CHECKPOINT_SHA256 = '9372fd6671940067c3eaa33868348c06deda49fd232940e521c3e70032adbf7a'
for folder in [ROOT/'src', ROOT/'experiments/E04', BASE, E07]:
    sys.path.insert(0, str(folder))

import numpy as np
import torch
from alternating_model import AlternatingReconstructor
from data import ClipCache, audit_cache, read_manifest
from diagnostics import Diagnostics
from evaluate_final import predict, read, save, sha
from training_ops import score_prediction, metrics_from_sums


def eligible_records(records, context):
    return [r for r in records if r['expected_frames_from_metadata'] >= context]


def status(phase, **values):
    item = {'phase':phase, 'pid':os.getpid(), 'updated_at_unix':time.time(), **values}
    save(OUT/'status.json', item)
    print(json.dumps(item), flush=True)


def frozen_model(device='mps'):
    if sha(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError('The preselected E07 checkpoint changed')
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    config = read(E07/'config.json')
    if saved['config'] != config or saved['state']['best_epoch'] != 5:
        raise ValueError('Expected the original E07 epoch-5 configuration')
    for name, digest in saved['provenance']['source_sha256'].items():
        path = ROOT/'src/reconstruction/model.py' if name == 'frozen/model.py' else (
            ROOT/'experiments'/name[7:] if name.startswith('frozen/') else E07/name)
        if sha(path) != digest:
            raise ValueError('Frozen E07 source changed: '+name)
    verified = read(SOURCE/'wandb_verification.json')
    if verified['artifact_state'] != 'COMMITTED' or not verified['file_digests_match']:
        raise ValueError('Original model artifact is not verified')
    model = AlternatingReconstructor(**{k:config[k] for k in
        ['context','joints','width','heads','blocks','ffn_expansion']})
    model.load_state_dict(saved['model'], strict=True)
    return model.eval().requires_grad_(False).to(device), config, saved


def cached_prediction(model, x, y, valid, record, batch_size, folder, index, identity_hash):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'clip_{index:04d}.npz'
    sidecar = path.with_suffix('.json')
    input_hash = hashlib.sha256(x.tobytes()+y.tobytes()+valid.tobytes()
        +record['video'].encode()+repr(record['fps']).encode()).hexdigest()
    reused = sidecar.exists()
    if reused:
        row = read(sidecar)
        if (row['identity_hash'] != identity_hash or row['input_sha256'] != input_hash
                or row['output_sha256'] != sha(path)):
            raise ValueError('Cached prediction identity or content changed')
        with np.load(path, allow_pickle=False) as stored:
            prediction = stored['prediction']
    else:
        prediction = predict(model, x, batch_size)
        temporary = path.with_suffix('.partial.npz')
        np.savez_compressed(temporary, prediction=prediction)
        temporary.replace(path)
        save(sidecar, {'identity_hash':identity_hash, 'input_sha256':input_hash,
                       'output_sha256':sha(path)})
    if prediction.shape != y.shape or prediction.dtype != np.float64 or not np.isfinite(prediction).all():
        raise ValueError('Invalid cached prediction shape, type or values')
    return prediction, reused


def evaluate_records(model, cache, records, config, folder, identity_hash, progress=None):
    sums = np.zeros(13); counts = np.zeros(13, dtype=np.int64)
    actions = defaultdict(lambda:[np.zeros(13),np.zeros(13,dtype=np.int64),0])
    groups = defaultdict(lambda:[np.zeros(13),np.zeros(13,dtype=np.int64)])
    diagnostics = Diagnostics(config['diagnostic_thresholds'])
    frames = windows = resumed = 0
    started = time.monotonic()
    total_windows = sum(r['expected_frames_from_metadata']-config['context']+1 for r in records)
    for index, record in enumerate(records):
        x,y,valid = cache.load(record['video'])
        pred,reused = cached_prediction(model,x,y,valid,record,config['evaluation_batch_size'],
                                       folder,index,identity_hash)
        resumed += int(reused)
        s,c = score_prediction(pred,y,valid); sums += s; counts += c
        actions[record['action']][0] += s; actions[record['action']][1] += c
        actions[record['action']][2] += len(x)
        groups[record['group']][0] += s; groups[record['group']][1] += c
        diagnostics.add(pred,x,y,valid,record['fps'])
        frames += len(x); windows += len(x)-cache.context+1
        if progress and (index == 0 or (index+1)%25 == 0 or index+1 == len(records)):
            elapsed = time.monotonic()-started
            progress(clips=index+1,total=len(records),frames=frames,windows=windows,
                     total_windows=total_windows,resumed_clips=resumed,elapsed_seconds=elapsed,
                     estimated_remaining_seconds=elapsed/windows*(total_windows-windows))
    result = metrics_from_sums(sums,counts)
    result.update(clips=len(records),frames=frames,windows=windows,
        per_action={k:{**metrics_from_sums(v[0],v[1]),'frames':v[2]} for k,v in sorted(actions.items())},
        mean_recording_group_rmse_mm=float(np.mean([metrics_from_sums(v[0],v[1])['coordinate_rmse_mm'] for v in groups.values()])),
        per_recording_group={hashlib.sha256(k.encode()).hexdigest()[:16]:metrics_from_sums(v[0],v[1]) for k,v in sorted(groups.items())},
        temporal=diagnostics.result(),resumed_clips=resumed,elapsed_evaluation_seconds=time.monotonic()-started)
    result['mean_action_rmse_mm'] = float(np.mean([v['coordinate_rmse_mm'] for v in result['per_action'].values()]))
    if abs(result['coordinate_rmse_mm']-result['temporal']['position_mm']['coordinate_rmse']) > 1e-8:
        raise ValueError('Independent coordinate and Euclidean-error scorers disagree')
    return result


def source_paths():
    paths = [HERE/'PLAN.md',Path(__file__),HERE/'verify.py', E07/'config.json',
             E07/'alternating_model.py',E07/'evaluate_final.py',E07/'diagnostics.py',
             E07/'epoch_evaluation.py',ROOT/'experiments/E04/occlusion.py',
             REFERENCE/'results.json',REFERENCE/'wandb_verification.json',
             BASE/'data.py',BASE/'training_ops.py',ROOT/'src/reconstruction/model.py']
    return {str(p.relative_to(ROOT)):p for p in paths}


def verify_reference_inputs(cache, records):
    reference = read(REFERENCE/'results.json')
    if sha(REFERENCE/'results.json') != REFERENCE_SHA256:
        raise ValueError('Published E08 reference result changed')
    verification = read(REFERENCE/'wandb_verification.json')
    if verification['artifact_state'] != 'COMMITTED' or not verification['file_digests_match']:
        raise ValueError('E08 result artifact is not verified')
    for index, record in enumerate(records):
        x,y,valid = cache.load(record['video'])
        digest = hashlib.sha256(x.tobytes()+y.tobytes()+valid.tobytes()
            +record['video'].encode()+repr(record['fps']).encode()).hexdigest()
        sidecar = read(REFERENCE_CACHE/'clips'/f'clip_{index:04d}.json')
        if sidecar['input_sha256'] != digest:
            raise ValueError('E07/E08 input, target, order or frame-rate mismatch')
    return {'matched_clips':len(records),'input_target_fingerprints_match':True,
            'reference_result_sha256':REFERENCE_SHA256,'e08_inference_repeated':False}


def write_report(result, reference, url):
    if ((result['clips'],result['frames'],result['valid_coordinates']) !=
        (reference['clips'],reference['frames'],reference['valid_coordinates'])):
        raise ValueError('E07/E08 scoring coverage differs')
    for key in ['coverage','thresholds']:
        if result['temporal'][key] != reference['temporal'][key]:
            raise ValueError('E07/E08 diagnostic coverage or thresholds differ: '+key)
    rows=[]
    for family,label in [('position_mm','Position (mm)'),('velocity_mm_s','Velocity (mm/s)'),
                         ('acceleration_mm_s2','Acceleration (mm/s²)')]:
        for key,statistic in [('coordinate_rmse','coordinate RMSE'),('mean_joint_error','mean joint error'),
                ('joint_error_sd','error SD'),('p95','error P95'),('p99','error P99')]:
            rows.append([label+' '+statistic,result['temporal'][family][key],reference['temporal'][family][key]])
    for family,key,label in [
        ('jerk_error_mm_s3','p99','Jerk-error P99 (mm/s³)'),
        ('predicted_jerk_magnitude_mm_s3','p99','Predicted jerk P99 (mm/s³; not error)'),
        ('predicted_acceleration_magnitude_mm_s2','p99','Predicted acceleration P99 (mm/s²; not error)'),
        ('velocity_error_spikes','events_per_joint_minute','Velocity-error spikes per joint-minute'),
        ('velocity_error_spikes','p95_duration_s','Spike duration P95 (s)'),
        ('velocity_error_spikes','fraction_valid_time_above_threshold','Fraction of valid time above spike threshold'),
        ('high_input_jump/position_mm','mean_joint_error','High-input-jump mean position error (mm)'),
        ('high_input_jump/velocity_mm_s','mean_joint_error','High-input-jump mean velocity error (mm/s)'),
        ('fast_reference_motion/position_mm','mean_joint_error','Fast-motion mean position error (mm)'),
        ('fast_reference_motion/velocity_mm_s','mean_joint_error','Fast-motion mean velocity error (mm/s)'),
        ('fast_speed_bias_mm_s','mean','Fast-motion signed speed bias (mm/s; target 0)'),
        ('fast_peak_diagnostic','mean_absolute_offset_s','Local peak absolute timing difference (s)'),
        ('fast_peak_diagnostic','median_local_peak_speed_ratio','Local peak speed ratio (target 1)')]:
        rows.append([label,result['temporal'][family][key],reference['temporal'][family][key]])
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['metric','E07_test','E08_test']);writer.writerows(rows)
    def flatten(value, prefix=''):
        output={}
        for name,item in value.items():
            key=f'{prefix}/{name}' if prefix else name
            if isinstance(item,dict):output.update(flatten(item,key))
            elif isinstance(item,(float,int)) and not isinstance(item,bool):output[key]=item
        return output
    a=flatten(result['temporal']);b=flatten(reference['temporal'])
    if set(a)!=set(b):raise ValueError('E07/E08 metric schemas differ')
    with (OUT/'all_metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['metric','E07_test','E08_test'])
        writer.writerows([key,a[key],b[key]] for key in sorted(a))
    differences={name:{'E07':a,'E08':b,'E08_minus_E07':b-a,
        'E08_minus_E07_percent':(b/a-1)*100 if a else None} for name,a,b in rows}
    save(OUT/'comparison.json',{'clips':result['clips'],'frames':result['frames'],
        'E07_run':result['run_id'],'E08_run':reference['run_id'],
        'E07_context':27,'E08_context':87,'E07_windows':result['windows'],'E08_windows':reference['windows'],
        'metrics':differences,'same_inputs_targets_and_thresholds':True,
        'E08_result_sha256':REFERENCE_SHA256,'training_performed':False,'selection_uses_test':False})
    with (OUT/'per_action.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['action','frames','E07_position_RMSE_mm','E08_position_RMSE_mm'])
        if set(result['per_action']) != set(reference['per_action']):raise ValueError('Action coverage differs')
        for name,item in result['per_action'].items():
            other=reference['per_action'][name]
            if (item['frames'],item['valid_coordinates']) != (other['frames'],other['valid_coordinates']):
                raise ValueError('Action frame or target counts differ')
            writer.writerow([name,item['frames'],item['coordinate_rmse_mm'],other['coordinate_rmse_mm']])
    lines=['# E07 versus E08 — frozen matched test','',
        '**Both checkpoints were selected at epoch 5 using validation. No training or test-based checkpoint selection.**','',
        'Same 1,142 test clips / 279,578 frames / 3,634,514 valid joint positions. The two 84/86-frame clips are excluded only to match E08 coverage; E07 could process them.',
        '', '| Metric | E07: 27 frames | E08: 87 frames |','| --- | ---: | ---: |']
    for name,a,b in rows:lines.append(f'| {name} | {a:.4f} | {b:.4f} |')
    position_change=differences['Position (mm) coordinate RMSE']['E08_minus_E07_percent']
    lines += ['',f'E08 position coordinate RMSE differs from E07 by {position_change:+.2f}% on these matched test frames. Other metrics must be read separately; lower predicted acceleration/jerk magnitude alone is not better reconstruction.',
        '', 'SD/P95/P99 describe Euclidean joint-error distributions, not variation across random seeds. Native-time adjacent differences use valid endpoints and never cross clips. Velocity-error tails are not direct visible-jitter measurements. Signed speed bias targets zero; local peak speed ratio targets one.',
        '', 'Original cached 2D detections, camera-frame hip-relative targets, unchanged confidence and masks; no filtering, augmentation, alignment or extra smoothing. E07 uses 249,886 complete 27-frame windows; the existing E08 result uses 181,366 complete 87-frame windows. Each model uniformly averages its overlapping predictions before each source frame is scored once. Identical diagnostic thresholds and input/target fingerprints are checked. Different overlap patterns and training exposure accompany the context change.',
        '', 'The E08 result is reused from its verified artifact without rerunning inference. This is a descriptive comparison of two fixed models on the supplied release split, not an independent-sample significance claim or proof of unseen-athlete generalization. This test partition was examined earlier in E02/E04/E08 work. The app remains on its validation-selected E08 model; no test-based replacement is automatic.',
        '', '[Full metric table, including joint and diagnostic subsets](all_metrics.csv) · [Movement table](per_action.csv)',
        '', f'[E07 test W&B]({url}) · [E08 test W&B]({reference['url']})']
    text='\n'.join(lines)+'\n'
    (OUT/'REPORT.md').write_text(text)
    (HERE/'REPORT.md').write_text(text.replace('(all_metrics.csv)','(results/all_metrics.csv)').replace('(per_action.csv)','(results/per_action.csv)'))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'job.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'completion.json').exists():
        print(json.dumps(read(OUT/'completion.json')));return
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Mac GPU required without CPU fallback')
    torch.set_num_threads(4)
    model,config,saved=frozen_model()
    check=read(HERE/'verification.json')
    source_hashes={name:sha(path) for name,path in source_paths().items()}
    if not check['passed'] or check['source_sha256'] != source_hashes:
        raise ValueError('Training-only verification does not match this evaluation')
    root=BASE/'cache/full_local'; manifest=BASE/'cache/clip_manifest.json'
    if (sha(manifest)!=config['split_manifest_sha256'] or sha(root/'file_index.json')!=config['file_index_sha256']
            or read(root/'contract.json')['sha256']!=config['prepared_contract_sha256']):
        raise ValueError('Prepared data or split version changed')
    all_records=read_manifest(manifest,'test_set'); records=eligible_records(all_records,87)
    reference=read(REFERENCE/'results.json')
    if sha(REFERENCE/'results.json')!=REFERENCE_SHA256:raise ValueError('E08 reference changed')
    if config['diagnostic_thresholds']!=reference['temporal']['thresholds']:raise ValueError('Diagnostic thresholds differ')
    if (len(all_records),sum(r['expected_frames_from_metadata'] for r in all_records),len(records),sum(r['expected_frames_from_metadata'] for r in records)) != (1144,279748,1142,279578):
        raise ValueError('Test coverage differs from the frozen plan')
    coverage={'partition':'test_set','total_clips':len(all_records),'total_frames':279748,'eligible_clips':1142,
        'eligible_frames':279578,'windows':249886,'excluded_frames':170,
        'short_clip_policy':'Use the same clips with at least 87 observed frames as E08; E07 itself needs only 27 frames','excluded':[{k:r[k] for k in ['video','group','action','fps','expected_frames_from_metadata']}
        for r in all_records if r['expected_frames_from_metadata']<87]}
    identity={'checkpoint_sha256':CHECKPOINT_SHA256,'selected_epoch':5,'config_sha256':sha(E07/'config.json'),
        'manifest_sha256':sha(manifest),'file_index_sha256':sha(root/'file_index.json'),
        'prepared_contract_sha256':config['prepared_contract_sha256'],'source_sha256':source_hashes,'coverage':coverage,'E08_result_sha256':REFERENCE_SHA256}
    for key in ['manifest_sha256','file_index_sha256','prepared_contract_sha256']:
        if identity[key]!=reference['identity'][key]:raise ValueError('E07/E08 data versions differ')
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (OUT/'identity.json').exists() and read(OUT/'identity.json')!=identity:
        raise ValueError('Evaluation identity changed; do not silently repeat the test')
    save(OUT/'identity.json',identity);save(OUT/'coverage.json',coverage)
    os.environ['WANDB_BASE_URL']=config['wandb_base_url']
    import wandb
    prior=read(OUT/'run.json') if (OUT/'run.json').exists() else None
    with wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],group='E07',
            id=prior['id'] if prior else uuid.uuid4().hex[:8],resume='allow',job_type='held-out-test',
            name='E07 — frozen matched test versus E08',dir=str(OUT),
            config={'checkpoint_epoch':5,'checkpoint_sha256':CHECKPOINT_SHA256,'context':27,'comparison_minimum_frames':87,
                'partition':'test_set','training':False,'input_treatment':'original_cached_detections',
                'test_clips':1142,'test_frames':279578,'excluded_short_clips':2,'selection_uses_test':False},
            settings=wandb.Settings(disable_git=True,init_timeout=90)) as run:
        launch={'id':run.id,'url':run.url,'status':'running','pid':os.getpid()}
        save(OUT/'run.json',launch)
        if not (OUT/'results.json').exists():
            status('checking_test_cache')
            cache=ClipCache(root,records,27,capacity=64);audit=audit_cache(cache)
            if not audit['cache_ready'] or audit['frames']!=279578:
                raise ValueError('Test cache failed integrity checks')
            save(OUT/'cache_audit.json',audit)
            matching=verify_reference_inputs(cache,records);save(OUT/'matched_inputs.json',matching)
            artifact=wandb.Artifact('e07-test-evaluation-inputs',type='evaluation-provenance')
            for name,path in source_paths().items():artifact.add_file(str(path),name=name)
            for path in [HERE/'verification.json',OUT/'identity.json',OUT/'coverage.json',OUT/'cache_audit.json',OUT/'matched_inputs.json']:
                artifact.add_file(str(path),name=path.name)
            logged=run.log_artifact(artifact);logged.wait(timeout=90)
            run.use_artifact('nathanteverett/3d-reconstruction/e07-alternating-results:v0')
            run.use_artifact('nathanteverett/3d-reconstruction/e08-held-out-test-results:v0')
            def progress(**values):
                status('evaluating_test',**values);run.log({'test_progress/clips':values['clips']})
            result=evaluate_records(model,cache,records,config,OUT/'clips',identity_hash,progress)
            if (result['clips'],result['frames'],result['windows'],result['valid_coordinates']) != (1142,279578,249886,audit['valid_targets']*3):
                raise ValueError('Final test coverage or target denominator mismatch')
            if sha(CHECKPOINT)!=CHECKPOINT_SHA256 or {n:sha(p) for n,p in source_paths().items()}!=source_hashes:
                raise ValueError('Frozen evaluation source or checkpoint changed')
            result.update(status='completed',identity=identity,run_id=run.id,url=run.url,training_performed=False,
                selection_uses_test=False,scope='First frozen E07 evaluation on the supplied test split; no unseen-athlete claim.')
            save(OUT/'results.json',result)
        else:
            result=read(OUT/'results.json')
            if result['identity']!=identity:raise ValueError('Completed result identity differs')
        status('publishing_results',clips=1142,total=1142)
        rows=write_report(result,reference,run.url)
        run.log({'test_metrics':wandb.Table(columns=['metric','E07_test','E08_test'],data=rows),
            'test_by_action':wandb.Table(columns=['action','coordinate_rmse_mm','frames'],data=[
                [name,m['coordinate_rmse_mm'],m['frames']] for name,m in result['per_action'].items()])})
        for family,stats in result['temporal'].items():
            if isinstance(stats,dict):
                for name,value in stats.items():
                    if isinstance(value,(float,int)):run.summary[f'test/{family}/{name}']=value
        run.summary.update({'status':'computation_completed','test_used':True,'training_performed':False,
                            'checkpoint_epoch':5,'selection_uses_test':False,'cloud_spend_usd':0})
        artifact=wandb.Artifact('e07-held-out-test-results',type='evaluation-results',metadata={'run_id':run.id,'checkpoint_sha256':CHECKPOINT_SHA256})
        files=['results.json','REPORT.md','metrics.csv','all_metrics.csv','per_action.csv','comparison.json','identity.json','coverage.json','cache_audit.json','matched_inputs.json']
        for name in files:artifact.add_file(str(OUT/name),name=name)
        logged=run.log_artifact(artifact)
        try:logged.wait(timeout=90)
        except Exception as error:save(OUT/'upload_wait_issue.json',{'computation_completed':True,'error':str(error)})
        launch.update(status='completed_verification_pending');save(OUT/'run.json',launch)
        run.summary['status']=launch['status']
    api=wandb.Api(timeout=45);remote=api.run(f"{config['wandb_entity']}/{config['wandb_project']}/{launch['id']}")
    artifacts=[a for a in remote.logged_artifacts() if a.type=='evaluation-results' and a.metadata.get('run_id')==launch['id']]
    if len(artifacts)!=1:raise ValueError('Result artifact is not uniquely available; do not repeat inference')
    artifact=artifacts[0]
    if artifact.state!='COMMITTED' or set(artifact.manifest.entries)!=set(files):
        raise ValueError('Result artifact is incomplete; do not repeat inference')
    for name,entry in artifact.manifest.entries.items():
        if base64.b64encode(hashlib.md5((OUT/name).read_bytes()).digest()).decode()!=entry.digest:
            raise ValueError('Result artifact content mismatch: '+name)
    verified={'state':remote.state,'artifact':artifact.qualified_name,'artifact_state':artifact.state,
              'files_verified':len(files),'file_digests_match':True,'test_inference_completed':True}
    save(OUT/'wandb_verification.json',verified)
    launch.update(status='completed',artifact=artifact.qualified_name,checkpoint_epoch=5,
                  coordinate_rmse_mm=result['coordinate_rmse_mm'],training_performed=False)
    remote.summary['status']='completed';remote.summary['results_artifact']=artifact.qualified_name;remote.summary.update()
    save(OUT/'completion.json',launch);save(OUT/'run.json',launch)
    for name in files+['completion.json','wandb_verification.json']:
        target=HERE/'results'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((OUT/name).read_bytes())
    status('completed',**launch)


if __name__ == '__main__':
    try:main()
    except BaseException as error:
        status('needs_attention',error=f'{type(error).__name__}: {error}')
        raise
