"""Bounded cost check of equivalent concurrent preprocessing on the same L4."""
import hashlib
import json
import sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from modal_frontend import image

for name in ['benchmark_parallel.py', 'preprocess_parallel.py']:
    image = image.add_local_file(HERE/name, f'/workspace/experiments/E10/{name}')
app = modal.App('3d-reconstruction-e10-pipeline-check')


@app.function(image=image, gpu='L4', cpu=(4, 4), memory=(16384, 16384), timeout=600,
              startup_timeout=300, max_containers=1, retries=0, scaledown_window=2,
              include_source=False, serialized=True)
def measure():
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path
    import torch
    begin = time.perf_counter()
    results = {}
    for name in ['skating', 'running_rotated', 'discus']:
        output = Path(f'/tmp/{name}.json')
        subprocess.run([sys.executable, '/workspace/experiments/E10/benchmark_parallel.py',
                        '--device', 'cuda', '--video', f'/inputs/{name}.mp4', '--output', str(output),
                        '--batches', '4', '8', '16', '--timed-batches', '8'], check=True, timeout=180)
        results[name] = json.loads(output.read_text())
    return {'gpu_name': torch.cuda.get_device_name(), 'results': results,
            'function_elapsed_seconds': time.perf_counter()-begin, 'training_started': False}


@app.local_entrypoint()
def main():
    output = HERE/'results/modal_l4_parallel_preprocessing.json'
    if output.exists():
        raise RuntimeError('Preserve the earlier result; version a new check before rerunning')
    names = ['modal_pipeline_check.py', 'modal_frontend.py', 'benchmark_frontend.py',
             'benchmark_parallel.py', 'preprocess_parallel.py', 'download_benchmark_inputs.py']
    hashes = {str((HERE/n).relative_to(ROOT)): hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
    result = measure.remote()
    result.update(modal_app_id=app.app_id, source_sha256=hashes, configured_compute_usd_per_hour=1.115712,
                  function_compute_cost_estimate_usd=result['function_elapsed_seconds']*1.115712/3600)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'result': str(output), 'function_seconds': result['function_elapsed_seconds'],
                      'function_compute_estimate_usd': result['function_compute_cost_estimate_usd']}))
