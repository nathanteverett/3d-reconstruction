"""Video -> motion file. Emits progress events for the app's processing screen."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from motion_tool import __version__, frontend, motion_file
from motion_tool.library import clip_dir, file_sha256
from motion_tool.lifting import LiftInput, load_lifter, run_lifter
from motion_tool.probe import probe
from motion_tool.skeleton import EDGES, HEAD_DEFINITION, JOINTS

STAGES = ['loading_models', 'detecting_2d', 'reconstructing_3d', 'writing']


class EngineError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _thumbnail(video: Path, out: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if ok:
        height, width = frame.shape[:2]
        scale = 480 / max(width, height)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, 82])


def run(video, *, library=None, lifter_spec=None, device='auto', emit=lambda event: None) -> dict:
    video = Path(video).expanduser().resolve()
    began = time.perf_counter()

    def stage(name, state='active', **extra):
        emit({'event': 'stage', 'stage': name, 'state': state, 'elapsed_s': round(time.perf_counter() - began, 2),
              **extra})

    info = probe(video)
    if not info['ok']:
        raise EngineError(info['reason'], info['message'])
    emit({'event': 'probe', **info})

    lifter = load_lifter(lifter_spec)
    sha = file_sha256(video)
    clip_id = sha[:16]
    folder = clip_dir(clip_id, library)
    folder.mkdir(parents=True, exist_ok=True)
    emit({'event': 'clip', 'clip_id': clip_id, 'folder': str(folder)})

    cache = folder / 'frontend.npz'
    cache_meta = folder / 'frontend.json'
    expected_meta = {'source_sha256': sha, 'frontend': frontend.pins(), 'tool': 'motion_tool frontend v1'}
    if cache.exists() and cache_meta.exists() and json.loads(cache_meta.read_text()) == expected_meta:
        stage('loading_models', 'skipped', note='2D detections reused from an earlier run')
        stage('detecting_2d', 'skipped', note='2D detections reused from an earlier run')
        result = frontend.load(cache)
        device_used = 'cached'
    else:
        stage('loading_models')
        device_used = frontend.pick_device(device)
        detect_began = [None]

        def on_batch(frame, total, preview, image_size):
            if detect_began[0] is None:
                detect_began[0] = time.perf_counter()
                stage('loading_models', 'done')
                stage('detecting_2d', total=total)
            elapsed = time.perf_counter() - detect_began[0]
            rate = frame / elapsed if elapsed > 0 else 0
            emit({'event': 'progress', 'stage': 'detecting_2d', 'frame': frame, 'total': total,
                  'elapsed_s': round(time.perf_counter() - began, 2),
                  'eta_s': round((total - frame) / rate, 1) if rate > 0 else None,
                  'preview': preview, 'image_size': image_size})

        result = frontend.extract(video, device_used, progress=on_batch)
        frontend.save(result, cache)
        cache_meta.write_text(json.dumps(expected_meta, indent=2) + '\n')
        stage('detecting_2d', 'done', missing_person_frames=result.missing_person_frames)

    if result.missing_person_frames == len(result.timestamps):
        raise EngineError('no_person', 'No person was found in the video. Use a clip with one person in view.')

    stage('reconstructing_3d', model=lifter.label)
    data = LiftInput(inputs=result.inputs, xy=result.xy13, scores=result.score13,
                     timestamps=result.timestamps, fps=result.fps, image_size=result.image_size)
    native = run_lifter(lifter, data)
    positions = None if native is None else motion_file.native_to_file_axes(native)
    stage('reconstructing_3d', 'done' if native is not None else 'skipped', model=lifter.label)

    stage('writing')
    extra_limits = []
    if native is None:
        extra_limits.append('No 3D model was connected when this file was made: 3D positions are unavailable. '
                            'image_2d holds the 2D detections in pixels.')
    elif not lifter.is_reconstruction:
        extra_limits.append(f'{lifter.label}: these positions are not a 3D reconstruction.')
    frames = len(result.timestamps)
    duration = float(result.timestamps[-1]) if frames else 0.0
    producer = {'tool': f'motion_tool {__version__}', 'frontend': frontend.pins(),
                'model': {'name': lifter.name, 'label': lifter.label,
                          'is_reconstruction': lifter.is_reconstruction, **lifter.describe()}}
    clip = {'duration_s': round(duration, 4), 'fps': round(result.fps, 4), 'frame_count': frames,
            'image_size': list(result.image_size), 'time_source': result.timestamp_source}
    doc = motion_file.build(t=result.timestamps, joints=JOINTS, edges=EDGES, clip=clip, producer=producer,
                            positions=positions, image_2d=result.xy13, head=HEAD_DEFINITION,
                            extra_limits=extra_limits)
    motion_file.write(folder / 'motion.json', doc)
    _thumbnail(video, folder / 'thumb.jpg')
    has_3d = positions is not None and bool(np.isfinite(positions).any())
    summary = {
        'id': clip_id, 'title': video.stem, 'source_name': video.name, 'source_path': str(video),
        'source_sha256': sha, 'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'duration_s': round(duration, 3), 'fps': round(result.fps, 3), 'frame_count': frames,
        'width': result.image_size[0], 'height': result.image_size[1], 'codec': info.get('codec'),
        'model': {'name': lifter.name, 'label': lifter.label, 'is_reconstruction': lifter.is_reconstruction},
        'has_3d': has_3d, 'missing_person_frames': result.missing_person_frames,
        'schema': motion_file.SCHEMA, 'device': device_used,
    }
    (folder / 'clip.json').write_text(json.dumps(summary, indent=2) + '\n')
    stage('writing', 'done')
    emit({'event': 'done', 'clip_id': clip_id, 'elapsed_s': round(time.perf_counter() - began, 2),
          'has_3d': has_3d})
    return summary
