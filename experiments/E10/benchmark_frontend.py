"""Measure the unchanged frozen frontend on this Mac before full-set extraction."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/E01'))
from common import read, save
from prepare import choose_box
from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['mps', 'cuda'], default='mps')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--output', type=Path, default=HERE / 'cache/frontend_benchmark.json')
    parser.add_argument('--batches', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--profile-stages', action='store_true')
    parser.add_argument('--timed-batches', type=int, default=4)
    args = parser.parse_args()
    if not all(0 < n <= 32 for n in args.batches):
        raise ValueError('Benchmark batch sizes must be between 1 and 32')
    if not 1 <= args.timed_batches <= 32:
        raise ValueError('Timed batches must be between 1 and 32')
    available = torch.backends.mps.is_available() if args.device == 'mps' else torch.cuda.is_available()
    if not available:
        raise RuntimeError(f'{args.device} access is required; no CPU model fallback')
    device = args.device
    synchronize = torch.mps.synchronize if device == 'mps' else torch.cuda.synchronize
    empty_cache = torch.mps.empty_cache if device == 'mps' else torch.cuda.empty_cache
    memory = torch.mps.driver_allocated_memory if device == 'mps' else torch.cuda.memory_reserved
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    pins = read(ROOT / 'experiments/E01/frontend_versions.json')
    models = {}
    for name, cls in [('person_model', RTDetrForObjectDetection), ('pose_model', VitPoseForPoseEstimation)]:
        kwargs = dict(revision=pins[name]['revision'], local_files_only=True)
        models[name] = (AutoImageProcessor.from_pretrained(pins[name]['name'], use_fast=False, **kwargs),
                        cls.from_pretrained(pins[name]['name'], **kwargs).eval().requires_grad_(False).to(device))
    detector_processor, detector = models['person_model']
    pose_processor, pose = models['pose_model']
    video = args.video or ROOT / 'analysis/data_audit_2026-11-30/samples/raw/data/train_set/S1/Axel_10_cam_1.mp4'
    cap = cv2.VideoCapture(str(video))
    images = []
    for _ in range((1 + args.timed_batches) * max(args.batches)):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError('Benchmark video ended unexpectedly')
        images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    height, width = images[0].height, images[0].width
    measurements = []
    with torch.inference_mode():
        for size in args.batches:
            times, allocated = [], []
            stage_times = {}
            previous = None
            for index in range(1 + args.timed_batches):
                current = images[index * size:(index + 1) * size]
                synchronize()
                begin = time.perf_counter()
                last_mark = [begin]

                def mark(name):
                    if args.profile_stages:
                        synchronize()
                        now = time.perf_counter()
                        if index:
                            stage_times.setdefault(name, []).append(now - last_mark[0])
                        last_mark[0] = now

                batch = detector_processor(images=current, return_tensors='pt').to(device)
                mark('detector_preprocessing_and_transfer')
                detector_output = detector(**batch)
                mark('person_detector_forward')
                detections = detector_processor.post_process_object_detection(
                    detector_output, target_sizes=[(height, width)] * size, threshold=.3)
                boxes = []
                for found in detections:
                    candidates = found['boxes'][found['labels'] == 0].cpu().numpy()
                    if not len(candidates):
                        raise RuntimeError('No person detection in benchmark')
                    previous = choose_box(candidates, previous).copy()
                    box = previous.copy()
                    box[2:] -= box[:2]
                    boxes.append([box.tolist()])
                mark('detector_postprocessing_and_box_selection')
                batch = pose_processor(images=current, boxes=boxes, return_tensors='pt').to(device)
                mark('pose_preprocessing_and_transfer')
                output = pose(**batch)
                mark('pose_forward')
                output.heatmaps = output.heatmaps.cpu()
                decoded = pose_processor.post_process_pose_estimation(output, boxes=boxes)
                assert len(decoded) == size
                assert all(np.isfinite(np.asarray(d[0]['keypoints'])).all() for d in decoded)
                mark('pose_cpu_postprocessing_and_transfer')
                synchronize()
                elapsed = time.perf_counter() - begin
                if index:
                    times.append(elapsed)
                allocated.append(memory())
            seconds = float(np.mean(times)) / size
            item = {'batch_size': size, 'timed_frames': args.timed_batches * size, 'seconds_per_frame': seconds,
                    'frames_per_second': 1 / seconds, 'sampled_memory_mb': max(allocated) / 1e6,
                    'hours_per_million_frames': seconds * 1e6 / 3600}
            if args.profile_stages:
                item['stage_seconds_per_frame'] = {name: float(np.mean(values)) / size
                                                   for name, values in stage_times.items()}
            measurements.append(item)
            save(args.output, {
                'device': device, 'frozen_frontend': pins, 'measurements': measurements,
                'video': str(video), 'torch_version': torch.__version__,
                'gpu_name': torch.cuda.get_device_name() if device == 'cuda' else 'Apple MPS',
                'cuda_version': torch.version.cuda if device == 'cuda' else None,
                'synchronized_stage_profiling': args.profile_stages,
                'memory_definition': 'Sampled driver allocation on MPS; sampled reserved allocator memory on CUDA; not peak.',
                'scope': 'Same image-only detection/crop/pose path; excludes video decoding, downloads, and training. '
                         f'One supplied view, {args.timed_batches} measured batches per size, float32.'})
            print(json.dumps(item), flush=True)
            del batch, output, detector_output, detections, decoded
            empty_cache()


if __name__ == '__main__':
    main()
