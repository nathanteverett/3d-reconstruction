"""Compare compute choices for E10 without changing model precision or weights."""
import hashlib
import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from modal_frontend import image

GPU = os.environ.get('E10_CHECK_GPU', 'L4')
RATES = {'L4': 1.115712, 'L40S': 2.267712, 'T4': 0.906912}
if GPU not in RATES:
    raise ValueError('Select a quoted GPU: L4, L40S, or T4')
app = modal.App('3d-reconstruction-e10-cost-check')


@app.function(image=image, gpu=GPU, cpu=(4, 4), memory=(16384, 16384), timeout=600,
              startup_timeout=300, max_containers=1, retries=0, scaledown_window=2,
              include_source=False, serialized=True)
def measure(profile):
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path
    import torch
    begin = time.perf_counter()
    results = {}
    for name in (['skating'] if profile else ['skating', 'running_rotated', 'discus']):
        out = Path(f'/tmp/{name}.json')
        cmd = [sys.executable, '/workspace/experiments/E10/benchmark_frontend.py', '--device', 'cuda',
               '--video', f'/inputs/{name}.mp4', '--output', str(out), '--timed-batches', '8']
        cmd += ['--batches', '8', '--profile-stages'] if profile else ['--batches', '4', '8', '16']
        subprocess.run(cmd, check=True, timeout=180)
        results[name] = json.loads(out.read_text())
    return {'gpu_name': torch.cuda.get_device_name(), 'results': results,
            'function_elapsed_seconds': time.perf_counter() - begin,
            'profile_stages': profile, 'training_started': False}


@app.local_entrypoint()
def main(profile: bool = False):
    output = HERE / f'results/modal_{GPU.lower()}_{"profile" if profile else "cost_check"}.json'
    if output.exists():
        raise RuntimeError('Preserve the previous measurement; version a new check before rerunning')
    sources = [Path(__file__), HERE/'modal_frontend.py', HERE/'benchmark_frontend.py',
               HERE/'download_benchmark_inputs.py']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    result = measure.remote(profile)
    result.update(gpu_request=GPU, configured_compute_usd_per_hour=RATES[GPU], modal_app_id=app.app_id,
                  source_sha256=hashes, function_compute_cost_estimate_usd=result['function_elapsed_seconds'] * RATES[GPU] / 3600)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(output), 'function_seconds': result['function_elapsed_seconds'],
                      'function_compute_estimate_usd': result['function_compute_cost_estimate_usd']}))
