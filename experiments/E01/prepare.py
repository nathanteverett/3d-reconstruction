"""Extract actual image-only frozen detections and independently construct 3D labels."""
import time
import numpy as np
import cv2
import torch
from PIL import Image
from common import ROOT, HERE, AUDIT, JOINT_NAMES, EDGES, read, save, sha256, start_run, artifact, freeze_inputs
from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation


def choose_box(boxes, previous):
    area = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    if previous is None:
        return boxes[area.argmax()]
    intersection = np.prod(np.maximum(0, np.minimum(boxes[:, 2:], previous[2:]) -
                                     np.maximum(boxes[:, :2], previous[:2])), axis=1)
    previous_area = np.prod(previous[2:] - previous[:2])
    iou = intersection / np.maximum(area + previous_area - intersection, 1e-6)
    return boxes[iou.argmax()] if iou.max() > 0 else boxes[area.argmax()]


def targets(video, width, height, fps):
    meta = read(video.with_suffix('.json'))
    if meta.get('rotation_ccw_90', False):
        raise ValueError('E01 is scoped to an unrotated clip; do not silently change camera axes')
    if (width, height) != (meta['video_width'], meta['video_height']) or abs(fps - meta['fps']) > .01:
        raise ValueError('Video/metadata geometry or timing disagree')
    raw = np.load(video.with_suffix('.npy'), allow_pickle=False)
    rig = read(AUDIT / 'reference/rig.json')['COCO_RM' if meta['type'] == 'rm' else 'COCO']
    names = meta['keypoint_name']
    mapping = [['L_Tragion', 'R_Tragion']] + [rig[str(j)] for j in range(5, 17)]
    world = np.stack([raw[:, [names.index(n) for n in group]].mean(axis=1) for group in mapping], axis=1)
    calibration = read(AUDIT / 'reference/cam_param.json')[meta['cam']]
    rotation = np.asarray(calibration['extrinsic_matrix'], dtype=np.float64).copy()
    rotation[1:] *= -1
    camera = (world - np.asarray(calibration['xyz'])) @ rotation.T
    if not np.isfinite(camera).all() or not (camera[..., 2] > 0).all():
        raise ValueError('Pilot labels must be finite and in front of the camera')
    root = camera[:, [7, 8]].mean(axis=1, keepdims=True)
    y = ((camera - root) / 1000).astype(np.float32)
    k = np.asarray(calibration['affine_intrinsics_matrix'])
    ideal_uv = camera[..., :2] / camera[..., 2:3] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    return y, ideal_uv, mapping, meta


def draw_audit(video, xy, scores, projected, boxes, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = sorted(set([0, len(xy)//4, len(xy)//2, 3*len(xy)//4, len(xy)-1,
                           int(np.argmin(scores[:, 0]))]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    cap = cv2.VideoCapture(str(video))
    for ax, index in zip(axes.flat, selected):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError('Cannot render detector inspection frame')
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        for a, b in EDGES:
            ax.plot(xy[index, [a, b], 0], xy[index, [a, b], 1], color='#00cde5', lw=1.5)
        ax.scatter(xy[index, :, 0], xy[index, :, 1], c='#00cde5', s=14)
        ax.scatter(projected[index, :, 0], projected[index, :, 1], c='#ff5a9e', s=18, marker='x')
        x0, y0, x1, y1 = boxes[index]
        ax.set_xlim(max(0, x0-30), min(bgr.shape[1], x1+30))
        ax.set_ylim(min(bgr.shape[0], y1+30), max(0, y0-30))
        ax.set_title(f'Frame {index} • head score {scores[index, 0]:.2f}')
        ax.axis('off')
    cap.release()
    fig.suptitle('E01 real frozen detections (cyan) and projected 3D labels (pink)\nLabel projections are inspection-only; no labels feed either detector.')
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main():
    config = read(HERE / 'config.json')
    pins = read(HERE / 'frontend_versions.json')
    cache = HERE / 'cache'
    cache.mkdir(exist_ok=True)
    video = AUDIT / 'samples/raw' / (config['clip'] + '.mp4')
    if '/train_set/' not in str(video):
        raise ValueError('This learning check is restricted to training data')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Run with local GPU access enabled')
    torch.set_num_threads(4)
    device = torch.device('mps')
    with start_run('prepare', config) as run:
        record = {'run_id': run.id, 'run_url': run.url, 'status': 'running'}
        save(cache / 'preparation_run.json', record)
        refs = freeze_inputs(run)
        models = {}
        for name, cls in [('person_model', RTDetrForObjectDetection), ('pose_model', VitPoseForPoseEstimation)]:
            kwargs = dict(revision=pins[name]['revision'], local_files_only=True)
            processor = AutoImageProcessor.from_pretrained(pins[name]['name'], use_fast=False, **kwargs)
            model = cls.from_pretrained(pins[name]['name'], **kwargs).eval().requires_grad_(False).to(device)
            models[name] = (processor, model)
        detector_processor, detector = models['person_model']
        pose_processor, pose = models['pose_model']
        cap = cv2.VideoCapture(str(video))
        width, height = (int(cap.get(p)) for p in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        previous = None
        coordinates, confidence, boxes, people = [], [], [], []
        begin = time.perf_counter()
        with torch.inference_mode():
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                inputs = detector_processor(images=image, return_tensors='pt').to(device)
                found = detector_processor.post_process_object_detection(
                    detector(**inputs), target_sizes=[(height, width)], threshold=config['person_threshold'])[0]
                candidates = found['boxes'][found['labels'] == 0].cpu().numpy()
                if len(candidates) == 0:
                    raise RuntimeError(f'No person detected in frame {len(coordinates)}; inspect before training')
                previous = choose_box(candidates, previous).copy()
                coco_box = previous.copy()
                coco_box[2:] -= coco_box[:2]
                inputs = pose_processor(images=image, boxes=[[coco_box.tolist()]], return_tensors='pt').to(device)
                output = pose(**inputs)
                # Heatmap decoding is deliberately CPU postprocessing, not a hidden model fallback.
                output.heatmaps = output.heatmaps.cpu()
                result = pose_processor.post_process_pose_estimation(output, boxes=[[coco_box.tolist()]])[0][0]
                coordinates.append(np.asarray(result['keypoints']))
                confidence.append(np.asarray(result['scores']))
                boxes.append(previous.copy())
                people.append(len(candidates))
                if len(coordinates) % 30 == 0:
                    elapsed = time.perf_counter() - begin
                    run.log({'preparation/frames': len(coordinates), 'preparation/elapsed_seconds': elapsed})
                    print(f'Frozen detections: {len(coordinates)} frames in {elapsed:.1f}s', flush=True)
        cap.release()
        torch.mps.synchronize()
        xy17, score17, boxes = np.asarray(coordinates), np.asarray(confidence), np.asarray(boxes)
        if xy17.shape[1:] != (17, 2) or not np.isfinite(xy17).all() or not np.isfinite(score17).all():
            raise ValueError('Unexpected/nonfinite frozen detections')
        xy = np.concatenate([xy17[:, [3, 4]].mean(axis=1, keepdims=True), xy17[:, 5:]], axis=1)
        scores = np.concatenate([score17[:, [3, 4]].min(axis=1, keepdims=True), score17[:, 5:]], axis=1)
        normalized = 2 * xy / width - np.array([1, height / width])
        x = np.concatenate([normalized, scores[..., None]], axis=-1).astype(np.float32)
        # Labels are loaded only after all image-only person/pose inference has completed.
        y, projected, mapping, meta = targets(video, width, height, fps)
        if len(x) != len(y):
            raise ValueError('Decoded video and target frame counts differ')
        valid = np.isfinite(y).all(axis=-1)
        data_path = cache / 'detected_training_clip.npz'
        np.savez_compressed(data_path, x=x, y=y, valid=valid, xy17=xy17, score17=score17,
                            xy=xy, scores=scores, boxes=boxes, fps=fps)
        error = np.linalg.norm(xy - projected, axis=-1)
        stats = {'frames': len(x), 'fps': fps, 'width': width, 'height': height,
                 'detection_seconds': time.perf_counter() - begin, 'detector_device': str(device),
                 'pose_postprocessing_device': 'cpu', 'fallback_enabled': False,
                 'valid_target_fraction': float(valid.mean()),
                 'head_score_min': float(scores[:, 0].min()), 'head_score_median': float(np.median(scores[:, 0])),
                 'body_projection_disagreement_median_px': float(np.median(error[:, 1:])),
                 'head_projection_disagreement_median_px': float(np.median(error[:, 0])),
                 'head_projection_disagreement_max_px': float(error[:, 0].max()),
                 'projection_disagreement_note': 'Diagnostic only: includes detector error, label definitions, calibration/distortion differences.',
                 'person_candidates_min_max': [min(people), max(people)]}
        draw_audit(video, xy, scores, projected, boxes, cache / 'detector_audit.png')
        files = [video, video.with_suffix('.npy'), video.with_suffix('.json'),
                 AUDIT / 'reference/rig.json', AUDIT / 'reference/cam_param.json',
                 data_path, HERE / 'config.json', HERE / 'prepare.py', HERE / 'common.py']
        manifest = {'experiment': 'E01', 'partition': 'train_only', 'clip': config['clip'],
                    'source_file': meta['source_file'], 'source_frame_range': [meta['source_start_frame'], meta['source_end_frame']],
                    'joint_names': JOINT_NAMES, 'raw_label_mapping': mapping,
                    'frozen_frontend': pins, 'diagnostics': stats,
                    'files': {str(p.relative_to(ROOT)): sha256(p) for p in files},
                    'upload_policy': 'Manifest/hash references only; raw video, labels, and cached coordinates remain local.'}
        save(cache / 'data_manifest.json', manifest)
        refs['data'] = artifact(run, 'e01-data-manifest', 'dataset-manifest', [cache / 'data_manifest.json'])
        run.summary.update(stats)
        record.update(status='completed', inputs=refs, diagnostics=stats)
        save(cache / 'preparation_run.json', record)
        print(f'Preparation complete: {run.url}', flush=True)


if __name__ == '__main__':
    main()
