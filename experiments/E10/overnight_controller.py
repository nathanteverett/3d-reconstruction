"""One cloud-resident job; no schedule, no model training, no unbounded retries."""
import json
import hashlib
import shutil
import time
from pathlib import Path

import modal
import wandb

from continuation_policy import scan_cache, stage_action


def run(job_id, original_function_id, worker, volume, state_store, control_volume, smoke=False):
    full_manifest = json.loads(Path('/opt/e10/expected.json').read_text())
    expected = ({n: full_manifest[n] for n in ['data/train_set/S1/Axel_10_cam_1.mp4',
                'data/train_set/S3/Running_0_cam_2.mp4', 'data/train_set/S5/Discus_10_cam_1.mp4']}
                if smoke else full_manifest)
    root = Path('/cache/pilot' if smoke else '/cache/full')
    out = Path('/control/overnight')/job_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    contract = json.loads((root/'contract.json').read_text())['sha256']
    state = {'job_id': job_id, 'phase': 'verifying' if smoke else 'waiting_for_initial_workers',
             'rounds': [], 'training_started': False, 'smoke': smoke,
             'max_additional_rounds': 2, 'seconds_per_worker_per_round': 14400,
             'created_unix': time.time(), 'contract_sha256': contract,
             'controller_call_id': modal.current_function_call_id()}
    deadline = time.monotonic()+13*3600

    def persist():
        state['updated_unix'] = time.time()
        path = out/'status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(path)
        state_store[job_id] = state
        control_volume.commit()

    def log_coverage(run, coverage):
        summary = {key: coverage[key] for key in
                   ['completed_clips', 'completed_frames', 'expected_clips', 'expected_frames']}
        summary['missing_clips'] = len(coverage['missing'])
        summary['integrity_errors'] = len(coverage['integrity_errors'])
        state['coverage'] = summary
        run.log({f'extraction/{k}': v for k, v in summary.items()})
        run.log({'extraction/fraction_of_release_frames': coverage['completed_frames']/coverage['expected_frames'],
                 'continuation/rounds_started': len(state['rounds'])})
        run.summary['continuation/phase'] = state['phase']
        print(json.dumps({'phase': state['phase'], **summary}), flush=True)

    with wandb.init(entity='nathanteverett', project='3d-reconstruction', group='E10',
                    mode='offline', dir=str(out),
                    job_type='continuation-check' if smoke else 'extraction-continuation',
                    name='E10-overnight-check' if smoke else 'E10-overnight-extraction',
                    config={'job_id': job_id, 'smoke': smoke, 'initial_function': original_function_id,
                            'expected_clips': len(expected), 'expected_frames': sum(expected.values()),
                            'max_additional_rounds': 2, 'worker_timeout_seconds': 14700,
                            'max_concurrent_gpus': 4, 'gpu': 'L4', 'augmentation': 'none',
                            'sampler_for_later_training': 'equal_recording_groups',
                            'training_started': False, 'contract_sha256': contract},
                    settings=wandb.Settings(disable_git=True, x_disable_stats=True, init_timeout=60)) as run:
        state['wandb_id'] = run.id
        state['wandb_offline_dir'] = str(Path(run.dir).parent)
        state['wandb_sync_status'] = 'pending_local_sync_no_cloud_credential'
        persist()
        sources = out/'source'
        sources.mkdir(exist_ok=True)
        hashes = {}
        for p in sorted(Path('/opt/e10/artifacts').glob('*')):
            shutil.copyfile(p, sources/p.name)
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
        state['source_snapshot_dir'] = str(sources)
        state['source_sha256'] = hashes
        try:
            if not smoke:
                original = modal.Function.from_id(original_function_id)
                quiet = 0
                while quiet < 2:
                    stats = original.get_current_stats()
                    quiet = quiet+1 if stats.num_running_inputs == 0 and stats.backlog == 0 and stats.num_total_runners == 0 else 0
                    state['initial_running_inputs'] = stats.num_running_inputs
                    state['initial_queued_inputs'] = stats.backlog
                    volume.reload()
                    coverage = scan_cache(root, expected, contract)
                    log_coverage(run, coverage)
                    persist()
                    if time.monotonic() > deadline:
                        raise TimeoutError('Initial workers did not finish within the overnight limit')
                    if quiet < 2:
                        time.sleep(60)
                for p in root.glob('shard_*_report.json'):
                    history = out/'history/initial'/p.name
                    history.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, history)
                control_volume.commit()

            for round_index in range(3):
                volume.reload()
                coverage = scan_cache(root, expected, contract, verify_hashes=True)
                log_coverage(run, coverage)
                action, shards = stage_action(expected, coverage, round_index, max_rounds=0 if smoke else 2)
                if action != 'continue':
                    state['phase'] = action
                    (out/'coverage.json').write_text(json.dumps(coverage, indent=2)+'\n')
                    persist()
                    break
                state['phase'] = 'extracting'
                stage = {'round': round_index+1, 'shards': shards, 'calls': {}, 'results': {},
                         'errors': {}, 'started_unix': time.time()}
                state['rounds'].append(stage)
                persist()
                for shard in shards:
                    call = worker.spawn(job_id, round_index+1, shard)
                    stage['calls'][str(shard)] = call.object_id
                    persist()
                pending = dict(stage['calls'])
                while pending:
                    for shard, call_id in list(pending.items()):
                        try:
                            result = modal.FunctionCall.from_id(call_id).get(timeout=0)
                            if result.get('duplicate_call'):
                                pending[shard] = result['duplicate_call']
                                stage['calls'][shard] = result['duplicate_call']
                                continue
                            stage['results'][shard] = result
                            del pending[shard]
                        except TimeoutError:
                            pass
                        except Exception as error:
                            stage['errors'][shard] = f'{type(error).__name__}: {error}'
                            del pending[shard]
                    volume.reload()
                    log_coverage(run, scan_cache(root, expected, contract))
                    persist()
                    if time.monotonic() > deadline:
                        for call_id in pending.values():
                            modal.FunctionCall.from_id(call_id).cancel()
                        raise TimeoutError('Overnight limit reached; saved clips remain resumable')
                    if pending:
                        time.sleep(60)
                stage['finished_unix'] = time.time()
                stage['configured_compute_upper_estimate_usd'] = len(shards)*14700/3600*1.115712
                run.log({'cloud/additional_compute_upper_estimate_usd': sum(s.get('configured_compute_upper_estimate_usd',len(s['shards'])*14700/3600*1.115712) for s in state['rounds'])})
                persist()
            run.summary['continuation/phase'] = state['phase']
            run.summary['extraction/verified_complete'] = state['phase'] == 'complete'
            run.summary['training/started'] = False
        except Exception as error:
            state['phase'] = 'error'
            state['error'] = f'{type(error).__name__}: {error}'
            persist()
            run.summary['continuation/phase'] = 'error'
            raise
        finally:
            persist()
    return {k: state[k] for k in ['job_id', 'phase', 'coverage', 'wandb_url', 'wandb_id'] if k in state}
