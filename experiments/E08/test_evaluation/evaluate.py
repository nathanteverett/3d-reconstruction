"""One frozen E08 test evaluation, with per-clip resume and separate publication."""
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
E08 = HERE.parent
ROOT = E08.parents[1]
BASE = ROOT/'experiments/E02'
OUT = E08/'cache/test_evaluation'
SOURCE = E08/'runs/5d16a15b'
CHECKPOINT = SOURCE/'best.pt'
CHECKPOINT_SHA256 = 'f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d'
for folder in [ROOT/'src', ROOT/'experiments/E04', BASE, E08]:
    sys.path.insert(0, str(folder))

import numpy as np
import torch
from alternating_model import AlternatingReconstructor
from data import ClipCache, audit_cache, read_manifest
from diagnostics import Diagnostics
from evaluate_final import predict, read, save, sha
from protocol import eligible_records
from training_ops import score_prediction, metrics_from_sums


def status(phase, **values):
    item = {'phase':phase, 'pid':os.getpid(), 'updated_at_unix':time.time(), **values}
    save(OUT/'status.json', item)
    print(json.dumps(item), flush=True)


def frozen_model(device='mps'):
    if sha(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError('The preselected E08 checkpoint changed')
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    config = read(E08/'config.json')
    if saved['config'] != config or saved['state']['best_epoch'] != 5:
        raise ValueError('Expected the original E08 epoch-5 configuration')
    for name, digest in saved['provenance']['source_sha256'].items():
        path = ROOT/'src/reconstruction/model.py' if name == 'frozen/model.py' else (
            ROOT/'experiments'/name[7:] if name.startswith('frozen/') else E08/name)
        if sha(path) != digest:
            raise ValueError('Frozen E08 source changed: '+name)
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
    paths = [HERE/'PLAN.md',Path(__file__),HERE/'verify.py', E08/'config.json',
             E08/'alternating_model.py',E08/'evaluate_final.py',E08/'diagnostics.py',
             E08/'epoch_evaluation.py',E08/'protocol.py',ROOT/'experiments/E04/occlusion.py',
             BASE/'data.py',BASE/'training_ops.py',ROOT/'src/reconstruction/model.py']
    return {str(p.relative_to(ROOT)):p for p in paths}


def write_report(result, validation, url):
    rows = []
    for family, label in [('position_mm','Position (mm)'),('velocity_mm_s','Velocity (mm/s)'),
                          ('acceleration_mm_s2','Acceleration (mm/s²)')]:
        for key, statistic in [('coordinate_rmse','coordinate RMSE'),('mean_joint_error','mean joint error'),
                ('joint_error_sd','error SD'),('p95','error P95'),('p99','error P99')]:
            rows.append([label+' '+statistic,validation['temporal'][family][key],result['temporal'][family][key]])
    for family,key,label in [
        ('jerk_error_mm_s3','p99','Jerk-error P99 (mm/s³)'),
        ('predicted_jerk_magnitude_mm_s3','p99','Predicted jerk P99 (mm/s³; not error)'),
        ('predicted_acceleration_magnitude_mm_s2','p99','Predicted acceleration P99 (mm/s²; not error)'),
        ('velocity_error_spikes','events_per_joint_minute','Velocity-error spikes per joint-minute'),
        ('velocity_error_spikes','p95_duration_s','Spike duration P95 (s)'),
        ('fast_speed_bias_mm_s','mean','Fast-motion signed speed bias (mm/s)'),
        ('fast_peak_diagnostic','mean_absolute_offset_s','Local peak absolute timing difference (s)'),
        ('fast_peak_diagnostic','median_local_peak_speed_ratio','Local peak speed ratio')]:
        rows.append([label,validation['temporal'][family][key],result['temporal'][family][key]])
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['metric','validation','test']);writer.writerows(rows)
    lines=['# E08 — final held-out test','',
        '**Frozen E08 epoch 5; no training or test-based selection.**',
        f"{result['clips']:,} test clips / {result['frames']:,} frames; two clips totaling 170 frames excluded by the pre-existing 87-frame no-padding rule.",
        '', '| Metric | Validation reference | Test |','| --- | ---: | ---: |']
    for name,valid,test in rows:
        lines.append(f'| {name} | {valid:.4f} | {test:.4f} |')
    lines += ['', 'Validation and test are different partitions, not paired samples. Values use camera-frame, hip-relative coordinates; no Procrustes or scale alignment. SD/P95/P99 are distributions of Euclidean joint errors. Adjacent native-time derivatives use valid endpoints and never cross clips. Predicted derivative magnitudes alone are not accuracy.',
        '', 'Original cached detections; no synthetic occlusion, filtering or presentation smoothing. Diagnostic thresholds are inherited from training. All 181,366 complete windows are averaged uniformly before each frame is scored once. E07 was not tested or selected against this result.',
        '', 'The supplied release split does not establish unseen-athlete generalization. Earlier E02/E04 work used this test partition, so this is the first E08 evaluation, not a claim that the test data was never examined during the entire project. E02/E04 published full-test scores include two additional short clips and are not direct matched rankings.',
        '', 'The selected model remains unchanged regardless of this result.', '', f'[W&B]({url})']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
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
    all_records=read_manifest(manifest,'test_set'); records=eligible_records(all_records,config['context'])
    if (len(all_records),sum(r['expected_frames_from_metadata'] for r in all_records),len(records),sum(r['expected_frames_from_metadata'] for r in records)) != (1144,279748,1142,279578):
        raise ValueError('Test coverage differs from the frozen plan')
    coverage={'partition':'test_set','total_clips':len(all_records),'total_frames':279748,'eligible_clips':1142,
        'eligible_frames':279578,'windows':181366,'excluded_frames':170,
        'short_clip_policy':config['short_clip_policy'],'excluded':[{k:r[k] for k in ['video','group','action','fps','expected_frames_from_metadata']}
        for r in all_records if r['expected_frames_from_metadata']<config['context']]}
    identity={'checkpoint_sha256':CHECKPOINT_SHA256,'selected_epoch':5,'config_sha256':sha(E08/'config.json'),
        'manifest_sha256':sha(manifest),'file_index_sha256':sha(root/'file_index.json'),
        'prepared_contract_sha256':config['prepared_contract_sha256'],'source_sha256':source_hashes,'coverage':coverage}
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (OUT/'identity.json').exists() and read(OUT/'identity.json')!=identity:
        raise ValueError('Evaluation identity changed; do not silently repeat the test')
    save(OUT/'identity.json',identity);save(OUT/'coverage.json',coverage)
    os.environ['WANDB_BASE_URL']=config['wandb_base_url']
    import wandb
    prior=read(OUT/'run.json') if (OUT/'run.json').exists() else None
    with wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],group='E08',
            id=prior['id'] if prior else uuid.uuid4().hex[:8],resume='allow',job_type='held-out-test',
            name='E08 — final frozen epoch 5 test',dir=str(OUT),
            config={'checkpoint_epoch':5,'checkpoint_sha256':CHECKPOINT_SHA256,'context':87,
                'partition':'test_set','training':False,'input_treatment':'original_cached_detections',
                'test_clips':1142,'test_frames':279578,'excluded_short_clips':2,'selection_uses_test':False},
            settings=wandb.Settings(disable_git=True,init_timeout=90)) as run:
        launch={'id':run.id,'url':run.url,'status':'running','pid':os.getpid()}
        save(OUT/'run.json',launch)
        if not (OUT/'results.json').exists():
            status('checking_test_cache')
            cache=ClipCache(root,records,87,capacity=64);audit=audit_cache(cache)
            if not audit['cache_ready'] or audit['frames']!=279578:
                raise ValueError('Test cache failed integrity checks')
            save(OUT/'cache_audit.json',audit)
            artifact=wandb.Artifact('e08-test-evaluation-inputs',type='evaluation-provenance')
            for name,path in source_paths().items():artifact.add_file(str(path),name=name)
            for path in [HERE/'verification.json',OUT/'identity.json',OUT/'coverage.json',OUT/'cache_audit.json']:
                artifact.add_file(str(path),name=path.name)
            logged=run.log_artifact(artifact);logged.wait(timeout=90)
            run.use_artifact('nathanteverett/3d-reconstruction/e08-context-results:v0')
            def progress(**values):
                status('evaluating_test',**values);run.log({'test_progress/clips':values['clips']})
            result=evaluate_records(model,cache,records,config,OUT/'clips',identity_hash,progress)
            if (result['clips'],result['frames'],result['windows'],result['valid_coordinates']) != (1142,279578,181366,audit['valid_targets']*3):
                raise ValueError('Final test coverage or target denominator mismatch')
            if sha(CHECKPOINT)!=CHECKPOINT_SHA256 or {n:sha(p) for n,p in source_paths().items()}!=source_hashes:
                raise ValueError('Frozen evaluation source or checkpoint changed')
            result.update(status='completed',identity=identity,run_id=run.id,url=run.url,training_performed=False,
                selection_uses_test=False,scope='First frozen E08 evaluation on the supplied test split; no unseen-athlete claim.')
            save(OUT/'results.json',result)
        else:
            result=read(OUT/'results.json')
            if result['identity']!=identity:raise ValueError('Completed result identity differs')
        status('publishing_results',clips=1142,total=1142)
        validation=read(SOURCE/'results.json')['history'][4]['validation']
        rows=write_report(result,validation,run.url)
        run.log({'test_metrics':wandb.Table(columns=['metric','validation_reference','test'],data=rows),
            'test_by_action':wandb.Table(columns=['action','coordinate_rmse_mm','frames'],data=[
                [name,m['coordinate_rmse_mm'],m['frames']] for name,m in result['per_action'].items()])})
        for family,stats in result['temporal'].items():
            if isinstance(stats,dict):
                for name,value in stats.items():
                    if isinstance(value,(float,int)):run.summary[f'test/{family}/{name}']=value
        run.summary.update({'status':'computation_completed','test_used':True,'training_performed':False,
                            'checkpoint_epoch':5,'selection_uses_test':False,'cloud_spend_usd':0})
        artifact=wandb.Artifact('e08-held-out-test-results',type='evaluation-results',metadata={'run_id':run.id,'checkpoint_sha256':CHECKPOINT_SHA256})
        files=['results.json','REPORT.md','metrics.csv','identity.json','coverage.json','cache_audit.json']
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
