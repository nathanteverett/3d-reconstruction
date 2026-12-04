"""Frozen 2D frontend: RT-DETR person boxes -> ViTPose-B joints, unchanged from E02.

Same person selection (threshold 0.3; largest first, then maximum IoU with the previous box),
batching and ear-midpoint aggregation as experiments/E02/infer_personal.py, so a lifter trained
on E02-style inputs sees the distribution it expects.
"""
from __future__ import annotations

import concurrent.futures
import json
from dataclasses import dataclass
from importlib import resources

import numpy as np

from motion_tool.skeleton import coco17_to_13

BATCH = 8
PERSON_THRESHOLD = 0.3
PERSON_LABEL = 0


def pins() -> dict:
    return json.loads(resources.files('motion_tool').joinpath('frontend_versions.json').read_text())


def choose_box(boxes: np.ndarray, previous):
    """Largest box first; afterwards the box overlapping the previous one most (E01 prepare.py)."""
    area = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    if previous is None:
        return boxes[area.argmax()]
    intersection = np.prod(np.maximum(0, np.minimum(boxes[:, 2:], previous[2:]) -
                                     np.maximum(boxes[:, :2], previous[:2])), axis=1)
    previous_area = np.prod(previous[2:] - previous[:2])
    iou = intersection / np.maximum(area + previous_area - intersection, 1e-6)
    return boxes[iou.argmax()] if iou.max() > 0 else boxes[area.argmax()]


def preprocess(processor, images, pool=None, boxes=None):
    """Run the unchanged per-image processor concurrently, preserving batch order."""
    import torch
    from transformers.image_processing_base import BatchFeature

    kwargs = {'boxes': boxes} if boxes is not None else {}
    if pool is None:
        return processor(images=images, return_tensors='pt', **kwargs)

    def one(index):
        args = {'boxes': [boxes[index]]} if boxes is not None else {}
        return processor(images=[images[index]], return_tensors='pt', **args)

    items = list(pool.map(one, range(len(images))))
    keys = set(items[0])
    if not all(set(item) == keys for item in items):
        raise ValueError('Inconsistent processor batch fields')
    return BatchFeature({key: torch.cat([item[key] for item in items], dim=0) for key in keys})


def pick_device(requested: str = 'auto') -> str:
    import torch

    if requested != 'auto':
        return requested
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def weights_cached() -> dict:
    """Which pinned frontend weights are already in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    status = {}
    for key, pin in pins().items():
        try:
            snapshot_download(pin['name'], revision=pin['revision'], local_files_only=True)
            status[key] = True
        except Exception:
            status[key] = False
    return status


def download_weights(emit=lambda event: None) -> None:
    from huggingface_hub import snapshot_download

    for key, pin in pins().items():
        emit({'event': 'download', 'model': pin['name'], 'state': 'started'})
        snapshot_download(pin['name'], revision=pin['revision'])
        emit({'event': 'download', 'model': pin['name'], 'state': 'done'})


@dataclass
class FrontendResult:
    inputs: np.ndarray  # (T, 13, 3): normalised x, y and raw score, exactly as the E02 reconstructor saw them
    xy13: np.ndarray  # (T, 13, 2) display-oriented pixels
    score13: np.ndarray  # (T, 13)
    timestamps: np.ndarray  # (T,) seconds from first frame
    fps: float
    image_size: tuple[int, int]  # (width, height), display orientation
    timestamp_source: str
    missing_person_frames: int


def load_models(device: str):
    import torch
    from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation

    models = {}
    for key, cls in [('person_model', RTDetrForObjectDetection), ('pose_model', VitPoseForPoseEstimation)]:
        pin = pins()[key]
        processor = AutoImageProcessor.from_pretrained(pin['name'], revision=pin['revision'], use_fast=False)
        model = cls.from_pretrained(pin['name'], revision=pin['revision']).eval().requires_grad_(False).to(device)
        models[key] = (processor, model)
    torch.set_num_threads(4)
    return models


def extract(video, device: str, progress=lambda **kw: None, preview_every: int = 1) -> FrontendResult:
    """Decode the whole clip and return 13-point 2D detections per frame.

    ``progress(frame=, total=, preview=, image_size=)`` is called after each batch of 8 frames.
    Every ``preview_every`` batches, ``preview`` holds the batch's last frame's 13 joints normalised
    to [0, 1] image coordinates (None otherwise, or when no person was found).
    """
    import cv2
    import torch
    from PIL import Image

    models = load_models(device)
    dp, detector = models['person_model']
    pp, pose = models['pose_model']
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    xy, scores, people, timestamps = [], [], [], []
    previous = None
    size = None
    batches = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
            while True:
                images = []
                for _ in range(BATCH):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    h, w = bgr.shape[:2]
                    if size is None:
                        size = (w, h)
                    if size != (w, h):
                        raise ValueError('Decoded dimensions changed mid-clip')
                    images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000)
                if not images:
                    break
                batch = preprocess(dp, images, pool).to(device)
                detected = dp.post_process_object_detection(
                    detector(**batch), target_sizes=[(h, w)] * len(images), threshold=PERSON_THRESHOLD)
                selected_images, crops, indices = [], [], []
                for image, found in zip(images, detected):
                    mask = found['labels'] == PERSON_LABEL
                    candidates = found['boxes'][mask].cpu().numpy()
                    index = len(xy)
                    people.append(len(candidates))
                    xy.append(np.full((17, 2), np.nan, dtype=np.float32))
                    scores.append(np.full(17, np.nan, dtype=np.float32))
                    if len(candidates):
                        previous = choose_box(candidates, previous).copy()
                        box = previous.copy()
                        box[2:] -= box[:2]
                        selected_images.append(image)
                        crops.append([box.tolist()])
                        indices.append(index)
                if selected_images:
                    pose_input = preprocess(pp, selected_images, pool, crops).to(device)
                    result = pose(**pose_input)
                    result.heatmaps = result.heatmaps.cpu()
                    for index, decoded in zip(indices, pp.post_process_pose_estimation(result, boxes=crops)):
                        xy[index] = np.asarray(decoded[0]['keypoints'], dtype=np.float32)
                        scores[index] = np.asarray(decoded[0]['scores'], dtype=np.float32)
                    del pose_input, result
                del batch, detected
                batches += 1
                preview = None
                if batches % max(1, preview_every) == 0 or len(images) < BATCH:
                    last17 = xy[-1]
                    if np.isfinite(last17).all():
                        last13, _ = coco17_to_13(last17[None], np.ones((1, 17), dtype=np.float32))
                        preview = (last13[0] / np.array(size, dtype=np.float32)).round(4).tolist()
                progress(frame=len(xy), total=max(expected, len(xy)), preview=preview,
                         image_size=list(size))
    finally:
        cap.release()
        del models, detector, pose
        if device == 'mps':
            torch.mps.empty_cache()
    if not xy:
        raise ValueError('No frames could be decoded')
    xy17 = np.asarray(xy)
    score17 = np.asarray(scores)
    xy13, score13 = coco17_to_13(xy17, score17)
    normalized = 2 * xy13 / size[0] - np.array([1, size[1] / size[0]])
    inputs = np.concatenate([normalized, score13[..., None]], axis=-1).astype(np.float32)
    ts = np.asarray(timestamps)
    timing = 'decoded presentation timestamps'
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        ts = np.arange(len(inputs)) / fps
        timing = 'uniform frame times from reported frame rate; decoder timestamps unusable'
    ts = ts - ts[0]
    return FrontendResult(inputs=inputs, xy13=xy13.astype(np.float32), score13=score13.astype(np.float32),
                          timestamps=ts, fps=fps, image_size=size, timestamp_source=timing,
                          missing_person_frames=int(np.sum(np.asarray(people) == 0)))


def save(result: FrontendResult, path) -> None:
    np.savez_compressed(path, inputs=result.inputs, xy13=result.xy13, score13=result.score13,
                        timestamps=result.timestamps, fps=result.fps, image_size=np.asarray(result.image_size),
                        timestamp_source=result.timestamp_source,
                        missing_person_frames=result.missing_person_frames)


def load(path) -> FrontendResult:
    with np.load(path) as d:
        return FrontendResult(inputs=d['inputs'], xy13=d['xy13'], score13=d['score13'],
                              timestamps=d['timestamps'], fps=float(d['fps']),
                              image_size=tuple(int(v) for v in d['image_size']),
                              timestamp_source=str(d['timestamp_source']),
                              missing_person_frames=int(d['missing_person_frames']))
