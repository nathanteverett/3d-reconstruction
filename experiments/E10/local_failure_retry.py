"""Mac-only diagnostic retry; never merge MPS detections into the CUDA cache."""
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
from prepare import choose_box
from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
from preprocess_parallel import preprocess
from target_geometry import construct_targets
from inspect_detection_failures import fetch

RECOVERED = 'data/valid_set/S1/Lutz_9_cam_5.mp4'
OUT = HERE/'cache/local_failure_retry_2026-12-01'
RESULT = HERE/'results/local_failure_retry_2026_12_01.json'


def gaps(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    parts = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    return [{'start': int(p[0]), 'end': int(p[-1]), 'frames': len(p)} for p in parts]


def main():
    if RESULT.exists():
        raise RuntimeError('Preserve the previous local result before repeating the diagnostic')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac GPU required; no implicit CPU fallback')
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    clips = read(HERE/'cache/failure_review_2026-12-01/review_manifest.json')['clips']
    clips.sort(key=lambda c: (c['video'] != RECOVERED, c['video']))
    for c in clips:
        if hashlib.sha256(Path(c['local_video']).read_bytes()).hexdigest() != c['source_sha256']:
            raise ValueError('Source video changed after download verification')
    # Fetch the recovered clip's labels before allocating GPU model memory.
    index = {r['name']: r for r in read(HERE/'cache/archive_index.json')}
    raw_path = fetch(index[RECOVERED[:-4]+'.npy'])
    metadata = read(HERE/'cache/all_metadata.json')
    pins = read(ROOT/'experiments/E01/frontend_versions.json')
    begin = time.perf_counter()
    result = {'status': 'running', 'device': 'mps', 'batch_size': 8, 'precision': 'float32',
              'cpu_threads': 4, 'preprocessing_workers': 4, 'threshold': .3,
              'frozen_frontend': pins, 'training_started': False, 'cuda_cache_changed': False,
              'scope': 'Full detector scans of eight clips; pose extraction only for the download-recovered clip.',
              'limits': ['MPS/batch-8 is a diagnostic comparison with CUDA/batch-16, not an exact replay.',
                         'Lower-score candidates are recorded for inspection only; no threshold or fallback is adopted.',
                         'Test clip is diagnostic only; detector policy must not be tuned on it.'], 'clips': []}
    save(RESULT, result)
    models = {}
    for key, cls in [('person_model', RTDetrForObjectDetection), ('pose_model', VitPoseForPoseEstimation)]:
        options = dict(revision=pins[key]['revision'], local_files_only=True)
        models[key] = (AutoImageProcessor.from_pretrained(pins[key]['name'], use_fast=False, **options),
                       cls.from_pretrained(pins[key]['name'], **options).eval().requires_grad_(False).to('mps'))
    dp, detector = models['person_model']
    pp, pose = models['pose_model']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for clip in clips:
            name = clip['video']
            t0 = time.perf_counter()
            cap = cv2.VideoCapture(clip['local_video'])
            width, height = (int(cap.get(p)) for p in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
            if abs(cap.get(cv2.CAP_PROP_FPS)-clip['fps']) > .01:
                raise ValueError('Video frame rate changed')
            frame_count, previous = 0, None
            maxima, counts, best_boxes, selected_boxes, top_scores, top_boxes = [], [], [], [], [], []
            xy, confidence = [], []
            while True:
                images = []
                for _ in range(8):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if not images:
                    break
                if time.perf_counter()-begin > 20*60:
                    raise TimeoutError('Local diagnostic exceeded its 20-minute bound')
                batch = preprocess(dp, images, pool).to('mps')
                output = detector(**batch)
                all_detections = dp.post_process_object_detection(output,
                    target_sizes=[(height, width)]*len(images), threshold=0.0)
                crops, batch_has_gap = [], False
                for found in all_detections:
                    person = found['labels'] == 0
                    boxes = found['boxes'][person].cpu().numpy()
                    scores = found['scores'][person].cpu().numpy()
                    order = np.argsort(-scores)
                    boxes, scores = boxes[order], scores[order]
                    maxima.append(float(scores[0]) if len(scores) else 0.)
                    best_boxes.append(boxes[0] if len(boxes) else np.full(4, np.nan))
                    ts, tb = np.full(3, np.nan), np.full((3, 4), np.nan)
                    ts[:min(3, len(scores))] = scores[:3]
                    tb[:min(3, len(scores))] = boxes[:3]
                    top_scores.append(ts); top_boxes.append(tb)
                    accepted = boxes[scores > .3]
                    counts.append(len(accepted))
                    if len(accepted):
                        previous = choose_box(accepted, previous).copy()
                        selected_boxes.append(previous)
                        box = previous.copy(); box[2:] -= box[:2]
                        crops.append([box.tolist()])
                    else:
                        selected_boxes.append(np.full(4, np.nan))
                        batch_has_gap = True
                if name == RECOVERED and not batch_has_gap:
                    pose_batch = preprocess(pp, images, pool, crops).to('mps')
                    pose_output = pose(**pose_batch)
                    pose_output.heatmaps = pose_output.heatmaps.cpu()
                    for item in pp.post_process_pose_estimation(pose_output, boxes=crops):
                        xy.append(np.asarray(item[0]['keypoints']))
                        confidence.append(np.asarray(item[0]['scores']))
                frame_count += len(images)
                if frame_count % 80 == 0:
                    print(json.dumps({'clip': name, 'frames_scanned': frame_count,
                                      'missing_person_frames': int(np.sum(np.asarray(counts) == 0))}), flush=True)
                del batch, output, all_detections
            cap.release()
            if frame_count != clip['expected_frames']:
                raise ValueError('Decoded frame count differs')
            counts = np.asarray(counts)
            maxima = np.asarray(maxima)
            ranges = gaps(counts == 0)
            directory = OUT/'diagnostics'/Path(name).parent/Path(name).stem
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory/'detector.npz', max_person_score=maxima, person_counts=counts,
                                top_person_boxes=np.asarray(best_boxes), selected_boxes=np.asarray(selected_boxes),
                                top_three_scores=np.asarray(top_scores), top_three_boxes=np.asarray(top_boxes))
            summary = {'video': name, 'frames': frame_count, 'missing_person_frames': int((counts == 0).sum()),
                       'missing_runs': ranges, 'longest_missing_run_frames': max((r['frames'] for r in ranges), default=0),
                       'minimum_person_score': float(maxima.min()), 'elapsed_seconds': time.perf_counter()-t0,
                       'candidate_pose_cache_saved': False}
            if 'failed_frame_index_zero_based' in clip:
                failure = clip['failed_frame_index_zero_based']
                summary.update(original_cuda_first_failure_frame=failure,
                               mps_person_score_at_original_failure=float(maxima[failure]),
                               mps_passes_original_failure=bool(counts[failure] > 0))
            if name == RECOVERED and not ranges:
                xy17, score17 = np.asarray(xy), np.asarray(confidence)
                if xy17.shape != (frame_count, 17, 2) or score17.shape != (frame_count, 17):
                    raise ValueError('Incomplete recovered pose output')
                if not np.isfinite(xy17).all() or not np.isfinite(score17).all():
                    raise ValueError('Nonfinite recovered detections')
                meta = metadata[name[:-4]+'.json']
                raw = np.load(raw_path, allow_pickle=False)
                y, valid, _, _ = construct_targets(raw, meta,
                    read(ROOT/'analysis/data_audit_2026-11-30/reference/cam_param.json'),
                    read(ROOT/'analysis/data_audit_2026-11-30/reference/rig.json'), (width, height))
                points = np.concatenate([xy17[:, [3, 4]].mean(axis=1, keepdims=True), xy17[:, 5:]], axis=1)
                scores = np.concatenate([score17[:, [3, 4]].min(axis=1, keepdims=True), score17[:, 5:]], axis=1)
                normalized = 2*points/width-np.array([1, height/width])
                x = np.concatenate([normalized, scores[..., None]], axis=-1).astype(np.float32)
                dest = OUT/'candidate'/Path(name).with_suffix('.npz')
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, x=x, y=y, valid=valid, xy17=xy17, score17=score17,
                                    person_boxes=np.asarray(selected_boxes), person_counts=counts, fps=clip['fps'])
                save(dest.with_suffix('.json'), {'video': name, 'frames': frame_count, 'device': 'mps',
                    'batch_size': 8, 'cache_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
                    'video_sha256': clip['source_sha256'], 'raw_targets_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    'frontend': pins, 'status': 'candidate_not_merged_into_cuda_cache',
                    'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
                summary.update(candidate_pose_cache_saved=True, valid_target_fraction=float(valid.mean()))
            result['clips'].append(summary)
            result['elapsed_seconds'] = time.perf_counter()-begin
            save(RESULT, result)
            print(json.dumps(summary), flush=True)
    result['status'] = 'completed'
    result['total_frames_scanned'] = sum(c['frames'] for c in result['clips'])
    result['missing_person_frames'] = sum(c['missing_person_frames'] for c in result['clips'])
    result['elapsed_seconds'] = time.perf_counter()-begin
    save(RESULT, result)
    print(json.dumps({'status': 'completed', 'frames': result['total_frames_scanned'],
                      'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
