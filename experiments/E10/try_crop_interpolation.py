"""Local review trial: interpolate crop boxes, predict poses from real images."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/E01'))
from common import read, save
from transformers import AutoImageProcessor, VitPoseForPoseEstimation
from preprocess_parallel import preprocess
from crop_box_interpolation import interpolate_boxes

OUT = HERE/'cache/crop_interpolation_trial_2026-12-01'
RESULT = HERE/'results/crop_interpolation_trial_2026_12_01.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if RESULT.exists():
        raise RuntimeError('Preserve the previous trial before rerunning')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac GPU required; no CPU fallback')
    torch.set_num_threads(4)
    source_manifest = read(HERE/'cache/failure_review_2026-12-01/review_manifest.json')
    sources = {r['video']: r for r in source_manifest['clips']}
    clips = [r for r in read(HERE/'results/local_failure_retry_2026_12_01.json')['clips'] if r['missing_runs']]
    pins = read(ROOT/'experiments/E01/frontend_versions.json')
    prepared = []
    for c in clips:
        name = c['video']; source = sources[name]
        if sha(source['local_video']) != source['source_sha256']:
            raise ValueError('Source video hash changed')
        detector_path = HERE/'cache/local_failure_retry_2026-12-01/diagnostics'/Path(name).parent/Path(name).stem/'detector.npz'
        with np.load(detector_path, allow_pickle=False) as d:
            original = d['selected_boxes'].copy()
            missing = d['person_counts'] == 0
            counts = d['person_counts'].copy()
        boxes, runs = interpolate_boxes(original, missing, max_gap=8)
        if int(missing.sum()) != c['missing_person_frames']:
            raise ValueError('Missing-frame accounting changed')
        prepared.append((c, source, boxes, original, missing, counts, runs, detector_path))
    config = {'device': 'mps', 'batch_size': 8, 'precision': 'float32', 'cpu_threads': 4,
              'cpu_preprocessing_workers': 4, 'max_gap_frames': 8, 'interpolation': 'linear_xyxy_between_immediate_observed_endpoints',
              'extrapolation': False, 'joint_coordinate_interpolation': False, 'detector_rerun': False,
              'detector_threshold_unchanged': .3, 'frontend': pins,
              'training_data_changed': False, 'cuda_cache_changed': False, 'training_started': False,
              'status': 'review_only_not_adopted', 'runtime_limit_seconds': 600,
              'source_sha256': {p.name: sha(p) for p in [Path(__file__), HERE/'crop_box_interpolation.py', HERE/'preprocess_parallel.py']}}
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT/'config.json', config)
    result = {'status': 'running', 'config': config, 'clips': []}
    save(RESULT, result)
    begin = time.perf_counter()
    pin = pins['pose_model']
    opts = dict(revision=pin['revision'], local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(pin['name'], use_fast=False, **opts)
    model = VitPoseForPoseEstimation.from_pretrained(pin['name'], **opts).eval().requires_grad_(False).to('mps')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for clip, source, boxes, original, missing, counts, runs, detector_path in prepared:
            name = clip['video']; clip_begin = time.perf_counter()
            cap = cv2.VideoCapture(source['local_video'])
            width, height = (int(cap.get(p)) for p in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
            fps = cap.get(cv2.CAP_PROP_FPS)
            if abs(fps-source['fps']) > .01:
                raise ValueError('Video frame rate differs')
            xy, score, offset = [], [], 0
            try:
                while True:
                    images = []
                    for _ in range(config['batch_size']):
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    if not images:
                        break
                    if time.perf_counter()-begin > config['runtime_limit_seconds']:
                        raise TimeoutError('Local interpolation trial exceeded ten minutes')
                    batch_boxes = boxes[offset:offset+len(images)].copy()
                    if len(batch_boxes) != len(images):
                        raise ValueError('More decoded frames than cached boxes')
                    batch_boxes[:, 2:] -= batch_boxes[:, :2]
                    crops = [[box.tolist()] for box in batch_boxes]
                    batch = preprocess(processor, images, pool, crops).to('mps')
                    prediction = model(**batch)
                    prediction.heatmaps = prediction.heatmaps.cpu()
                    for item in processor.post_process_pose_estimation(prediction, boxes=crops):
                        xy.append(np.asarray(item[0]['keypoints']))
                        score.append(np.asarray(item[0]['scores']))
                    offset += len(images)
                    del batch, prediction
            finally:
                cap.release()
            xy17, score17 = np.asarray(xy), np.asarray(score)
            if xy17.shape != (clip['frames'], 17, 2) or score17.shape != (clip['frames'], 17):
                raise ValueError('Incomplete pose output')
            if not np.isfinite(xy17).all() or not np.isfinite(score17).all():
                raise ValueError('Nonfinite pose output')
            points13 = np.concatenate([xy17[:, [3, 4]].mean(axis=1, keepdims=True), xy17[:, 5:]], axis=1)
            scores13 = np.concatenate([score17[:, [3, 4]].min(axis=1, keepdims=True), score17[:, 5:]], axis=1)
            normalized = 2*points13/width-np.array([1, height/width])
            x = np.concatenate([normalized, scores13[..., None]], axis=-1).astype(np.float32)
            destination = OUT/'poses'/Path(name).with_suffix('.npz')
            destination.parent.mkdir(parents=True, exist_ok=True)
            # No 3D target array or training manifest: review inputs cannot be
            # consumed as a complete training cache by the existing loader.
            np.savez_compressed(destination, x=x, xy17=xy17, score17=score17,
                xy13=points13, score13=scores13, person_boxes=boxes,
                observed_person_boxes=original, interpolated_crop=missing,
                original_person_counts=counts, fps=fps, image_size=[width, height])
            summary = {'video': name, 'frames': offset, 'interpolated_frames': int(missing.sum()), 'gaps': runs,
                'observed_boxes_preserved': bool(np.array_equal(boxes[~missing], original[~missing])),
                'all_predicted_coordinates_finite': True, 'elapsed_seconds': time.perf_counter()-clip_begin,
                'recovered_body_score_mean': float(score17[missing, 5:].mean()),
                'recovered_body_score_min': float(score17[missing, 5:].min()),
                'score_note': 'Pose heatmap scores are not calibrated correctness probabilities.'}
            save(destination.with_suffix('.json'), {**summary, 'status': 'review_only', 'source_video_sha256': source['source_sha256'],
                'detector_cache_sha256': sha(detector_path), 'pose_cache_sha256': sha(destination), 'config': config})
            result['clips'].append(summary)
            save(RESULT, result)
            print(json.dumps(summary), flush=True)
    result.update(status='completed_review_pending', elapsed_seconds=time.perf_counter()-begin,
                  total_pose_frames=sum(c['frames'] for c in result['clips']),
                  total_interpolated_frames=sum(c['interpolated_frames'] for c in result['clips']),
                  total_gaps=sum(len(c['gaps']) for c in result['clips']))
    save(RESULT, result)
    print(json.dumps({k: result[k] for k in ['status', 'elapsed_seconds', 'total_pose_frames', 'total_interpolated_frames', 'total_gaps']}), flush=True)


if __name__ == '__main__':
    main()
