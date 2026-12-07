"""Bounded private CUDA preflight; never starts full extraction or training."""
import hashlib
import json
import shlex
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/E10'
PINS = json.loads((ROOT / 'experiments/E01/frontend_versions.json').read_text())
CLIPS = {
    'skating': 'S1/Axel_10_cam_1.mp4',
    'running_rotated': 'S3/Running_0_cam_2.mp4',
    'discus': 'S5/Discus_10_cam_1.mp4',
}


# Match the local inference libraries; keep CUDA dependencies isolated from E01.
download_code = ('from huggingface_hub import snapshot_download; '
                 f'pins = {PINS!r}; '
                 '[snapshot_download(repo_id=pin["name"], revision=pin["revision"], '
                 'allow_patterns=["*.json", "*.safetensors"]) for pin in pins.values()]')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.15.0', 'torchvision==0.29.2', 'transformers==4.57.6',
                      'numpy==2.5.5', 'pillow==13.0.0', 'opencv-python-headless==5.1.0.95',
                      'scipy==1.18.1', 'huggingface_hub==0.36.2', 'safetensors==0.8.0')
         .env({'HF_HOME': '/models', 'HF_HUB_DISABLE_TELEMETRY': '1',
               'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})
         .run_commands('python -c ' + shlex.quote(download_code))
         .add_local_file(HERE / 'download_benchmark_inputs.py', '/setup/download_benchmark_inputs.py', copy=True)
         .run_commands('python /setup/download_benchmark_inputs.py'))
for relative in ['experiments/E01/common.py', 'experiments/E01/prepare.py',
                 'experiments/E01/frontend_versions.json', 'experiments/E10/benchmark_frontend.py']:
    image = image.add_local_file(ROOT / relative, '/workspace/' + relative)

app = modal.App('3d-reconstruction-e10-preflight')


@app.function(image=image, gpu='L4', cpu=(4, 4), memory=(16384, 16384),
              timeout=600, startup_timeout=300, max_containers=1, retries=0,
              scaledown_window=2, include_source=False, serialized=True)
def benchmark():
    import importlib.metadata
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path
    import torch

    start = time.perf_counter()
    result = {'gpu': torch.cuda.get_device_name(), 'results': {}, 'training_started': False,
              'packages': {name: importlib.metadata.version(name) for name in
                           ['torch', 'torchvision', 'transformers', 'numpy', 'pillow',
                            'opencv-python-headless', 'scipy', 'huggingface_hub', 'safetensors']}}
    for name in ['skating', 'running_rotated', 'discus']:
        output = Path(f'/tmp/{name}.json')
        subprocess.run([sys.executable, '/workspace/experiments/E10/benchmark_frontend.py',
                        '--device', 'cuda', '--video', f'/inputs/{name}.mp4',
                        '--output', str(output), '--batches', '1', '4', '8', '16',
                        '--timed-batches', '8'], check=True, timeout=180)
        result['results'][name] = json.loads(output.read_text())
    result['function_elapsed_seconds'] = time.perf_counter() - start
    # Estimate only: dashboard billing additionally includes startup/build costs.
    result['configured_compute_usd_per_hour'] = 1.115712
    result['function_compute_cost_estimate_usd'] = result['function_elapsed_seconds'] * 1.115712 / 3600
    return result


@app.local_entrypoint()
def main():
    output = HERE / 'results/modal_l4_frontend_benchmark.json'
    if output.exists():
        raise RuntimeError('Preserve the previous result; version a new benchmark before rerunning')
    source_paths = [Path(__file__), HERE / 'benchmark_frontend.py', HERE / 'download_benchmark_inputs.py', ROOT / 'experiments/E01/common.py',
                    ROOT / 'experiments/E01/prepare.py', ROOT / 'experiments/E01/frontend_versions.json']
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    clip_hashes = {name: hashlib.sha256((ROOT / 'analysis/data_audit_2026-11-30/samples/raw/data/train_set' / relative).read_bytes()).hexdigest()
                   for name, relative in CLIPS.items()}
    result = benchmark.remote()
    result.update(source_sha256=source_hashes, input_video_sha256=clip_hashes,
                  frozen_frontend=PINS, modal_app_id=app.app_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'result': str(output), 'elapsed_seconds': result['function_elapsed_seconds'],
                      'estimated_function_compute_usd': result['function_compute_cost_estimate_usd']}, indent=2))
