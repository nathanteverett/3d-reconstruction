"""Prepare a separate local IMG_6066 app entry from cached original detections."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from motion_tool import frontend, library, motion_file
from motion_tool.lifting import LiftInput, run_lifter
from motion_tool.paths import library_dir
from motion_tool.skeleton import JOINTS, EDGES
from e08_adapter import E08Lifter, ROOT, HERE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    original = library.resolve('77c408353c53e3bf')
    source = ROOT / 'IMG_6066.MOV'
    if library.file_sha256(source) != original['source_sha256']:
        raise ValueError('Source video no longer matches the cached detections')
    original_folder = library.clip_dir(original['id'])
    cache = original_folder / 'frontend.npz'
    metadata = json.loads((original_folder / 'frontend.json').read_text())
    if metadata['source_sha256'] != original['source_sha256'] or metadata['frontend'] != frontend.pins():
        raise ValueError('Cached frontend provenance differs')
    result = frontend.load(cache)
    if result.inputs.shape != (898, 13, 3) or not np.isfinite(result.inputs).all():
        raise ValueError('Unexpected IMG_6066 cache shape or coverage')

    model = E08Lifter()
    data = LiftInput(inputs=result.inputs, xy=result.xy13, scores=result.score13,
                     timestamps=result.timestamps, fps=result.fps, image_size=result.image_size)
    positions = run_lifter(model, data)
    if not np.isfinite(positions).all():
        raise ValueError('Incomplete reconstructed frame coverage')
    model_info = {'name': model.name, 'label': model.label, 'is_reconstruction': True,
                  **model.describe()}
    identity = hashlib.sha256((original['source_sha256'] + model.checkpoint_sha256
                               + library.file_sha256(cache)).encode()).hexdigest()[:16]
    output = HERE.parent / 'cache/app_preview' / identity
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'reconstruction.npz', positions=positions, timestamps=result.timestamps)
    original_doc = library.load_motion(original['id']).doc
    doc = motion_file.build(t=result.timestamps, joints=JOINTS, edges=EDGES,
        clip=original_doc['clip'], producer={**original_doc['producer'], 'model': model_info},
        positions=motion_file.native_to_file_axes(positions), image_2d=result.xy13,
        extra_limits=['E08 epoch 5, 87-frame context. Original detector inputs; no added filter or smoothing. '
                      'This personal video has no reference 3D labels.'])
    motion_file.write(output / 'motion.json', doc)

    proxy_manifest = json.loads((ROOT / 'experiments/E03/cache/app_preview/playback_proxy.json').read_text())
    proxy = Path(proxy_manifest['proxy'])
    if not proxy.is_file() or proxy_manifest['frames'] != len(result.timestamps):
        raise ValueError('Verified playback-compatible video is missing or has different coverage')
    summary = {**original, 'id': identity, 'title': 'IMG_6066 · E08 · 87 frames',
               'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'source_path': str(proxy), 'source_name': proxy.name,
               'original_source_path': str(source),
               'model': {k: model_info[k] for k in ['name', 'label', 'is_reconstruction']},
               'device': model.device, 'has_3d': True}
    (output / 'clip.json').write_text(json.dumps(summary, indent=2) + '\n')
    if (original_folder / 'thumb.jpg').exists():
        shutil.copyfile(original_folder / 'thumb.jpg', output / 'thumb.jpg')
    loaded = motion_file.read(output / 'motion.json')
    np.testing.assert_allclose(loaded.positions, motion_file.native_to_file_axes(positions),
                               atol=.00005001, rtol=0)
    np.testing.assert_allclose(loaded.image_2d, result.xy13, atol=.050001, rtol=0)
    manifest = {'clip_id': identity, 'model': model_info, 'frames': len(result.timestamps),
                'frontend_cache': str(cache), 'frontend_sha256': library.file_sha256(cache),
                'source_video': str(source), 'source_sha256': original['source_sha256'],
                'playback_video_reused': str(proxy), 'output_folder': str(output),
                'finite_positions': True, 'test_set_used': False, 'uploaded': False,
                'weights_copied': False, 'detector_rerun': False,
                'roundtrip_max_error_m': float(np.max(np.abs(loaded.positions -
                                              motion_file.native_to_file_axes(positions))))}
    if args.install:
        destination = library_dir() / identity
        if destination.exists():
            if library.file_sha256(destination / 'motion.json') != library.file_sha256(output / 'motion.json'):
                raise ValueError('Existing E08 app entry differs; refusing to overwrite it')
        else:
            destination.mkdir(parents=True)
            for name in ['clip.json', 'motion.json', 'thumb.jpg']:
                if (output / name).exists():
                    shutil.copyfile(output / name, destination / name)
        manifest['installed_library_folder'] = str(destination)
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
