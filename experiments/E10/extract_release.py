"""Resumable frozen frontend extraction; private coordinates stay in the output cache."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'experiments/E01'))
sys.path.insert(0, str(ROOT/'analysis/data_audit_2026-11-30'))
from common import read, save
from prepare import choose_box
from fetch_samples import RemoteFile, ARCHIVES
from preprocess_parallel import preprocess
from target_geometry import construct_targets
from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation


class Frontend:
    def __init__(self, pins, batch_size):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; no CPU model fallback')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.batch_size = batch_size
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.models = {}
        for name, cls in [('person_model', RTDetrForObjectDetection), ('pose_model', VitPoseForPoseEstimation)]:
            options = dict(revision=pins[name]['revision'], local_files_only=True)
            self.models[name] = (AutoImageProcessor.from_pretrained(pins[name]['name'], use_fast=False, **options),
                                 cls.from_pretrained(pins[name]['name'], **options).eval().requires_grad_(False).cuda())

    def infer(self, video, expected_frames, expected_size, expected_fps):
        dp, detector = self.models['person_model']
        pp, pose = self.models['pose_model']
        cap = cv2.VideoCapture(str(video))
        width, height = (int(cap.get(prop)) for prop in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (width, height) != tuple(expected_size) or abs(fps-expected_fps) > .01:
            cap.release()
            raise ValueError('Video geometry/fps disagrees with the release metadata')
        previous = None
        xy, confidence, all_boxes, counts = [], [], [], []
        try:
            with torch.inference_mode():
                while True:
                    images = []
                    for _ in range(self.batch_size):
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    if not images:
                        break
                    batch = preprocess(dp, images, self.pool).to('cuda')
                    detected = dp.post_process_object_detection(detector(**batch),
                        target_sizes=[(height, width)]*len(images), threshold=.3)
                    crops = []
                    for found in detected:
                        candidates = found['boxes'][found['labels'] == 0].cpu().numpy()
                        if len(candidates) == 0:
                            raise ValueError(f'No person detection at frame {len(all_boxes)}; clip requires review')
                        previous = choose_box(candidates, previous).copy()
                        all_boxes.append(previous)
                        counts.append(len(candidates))
                        box = previous.copy()
                        box[2:] -= box[:2]
                        crops.append([box.tolist()])
                    batch = preprocess(pp, images, self.pool, crops).to('cuda')
                    output = pose(**batch)
                    output.heatmaps = output.heatmaps.cpu()
                    decoded = pp.post_process_pose_estimation(output, boxes=crops)
                    for item in decoded:
                        xy.append(np.asarray(item[0]['keypoints']))
                        confidence.append(np.asarray(item[0]['scores']))
        finally:
            cap.release()
        xy, confidence = np.asarray(xy), np.asarray(confidence)
        if xy.shape != (expected_frames, 17, 2) or confidence.shape != (expected_frames, 17):
            raise ValueError('Decoded frame count or detector skeleton shape disagrees')
        if not np.isfinite(xy).all() or not np.isfinite(confidence).all():
            raise ValueError('Nonfinite 2D detections require review')
        return xy, confidence, np.asarray(all_boxes), np.asarray(counts), (width, height)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--runtime-seconds', type=int, default=3600)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or not 1 <= args.batch_size <= 16:
        raise ValueError('Invalid shard or batch size')
    args.output.mkdir(parents=True, exist_ok=True)
    pins = read(ROOT/'experiments/E01/frontend_versions.json')
    cameras = read(ROOT/'analysis/data_audit_2026-11-30/reference/cam_param.json')
    rig = read(ROOT/'analysis/data_audit_2026-11-30/reference/rig.json')
    source_paths = [Path(__file__), HERE/'preprocess_parallel.py', HERE/'target_geometry.py',
                    ROOT/'experiments/E01/prepare.py', ROOT/'experiments/E01/frontend_versions.json']
    contract = {'frontend': pins, 'precision': 'float32', 'batch_size': args.batch_size,
                'cpu_preprocessing_workers': 4,
                'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                'calibration_sha256': hashlib.sha256(json.dumps(cameras, sort_keys=True).encode()).hexdigest(),
                'rig_sha256': hashlib.sha256(json.dumps(rig, sort_keys=True).encode()).hexdigest()}
    contract_hash = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if (args.output/'contract.json').exists() and read(args.output/'contract.json')['sha256'] != contract_hash:
        raise ValueError('This output directory belongs to a different extraction contract')
    save(args.output/'contract.json', {**contract, 'sha256': contract_hash})
    remote = RemoteFile(*ARCHIVES['raw'])
    start = time.perf_counter()
    report = {'shard': args.shard, 'shards': args.shards, 'contract_sha256': contract_hash,
              'completed': [], 'failures': [], 'reused': [], 'remaining': [], 'training_started': False}
    frontend = Frontend(pins, args.batch_size)
    with zipfile.ZipFile(remote) as archive, tempfile.TemporaryDirectory() as temporary:
        names = sorted(n for n in archive.namelist() if n.endswith('.mp4') and n.startswith('data/')
                       and n.split('/')[1] in ['train_set', 'valid_set', 'test_set'])
        if args.only:
            if not set(args.only).issubset(names):
                raise ValueError('Requested clip absent from release')
            names = [n for n in names if n in args.only]
        names = names[args.shard::args.shards]
        for index, name in enumerate(names):
            if time.perf_counter()-start >= args.runtime_seconds:
                report['remaining'] = names[index:]
                break
            dest = args.output/'clips'/Path(name).with_suffix('.npz')
            sidecar = dest.with_suffix('.json')
            if dest.exists() and sidecar.exists():
                record = read(sidecar)
                if record['contract_sha256'] == contract_hash and hashlib.sha256(dest.read_bytes()).hexdigest() == record['cache_sha256']:
                    report['reused'].append(name)
                    continue
                raise ValueError('Existing output has a different contract or invalid hash; preserve and inspect it')
            try:
                clip_start = time.perf_counter()
                base = name[:-4]
                meta = json.loads(archive.read(base+'.json'))
                raw_bytes = archive.read(base+'.npy')
                raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                content = archive.read(name)  # zipfile verifies each member CRC.
                video = Path(temporary)/'view.mp4'
                video.write_bytes(content)
                frames = meta['source_end_frame']-meta['source_start_frame']+1
                size = (meta['video_height'], meta['video_width']) if meta.get('rotation_ccw_90',False) else (meta['video_width'], meta['video_height'])
                y, valid, _, mapping = construct_targets(raw, meta, cameras, rig, size)
                xy17, score17, boxes, people, size = frontend.infer(video, frames, size, meta['fps'])
                xy = np.concatenate([xy17[:, [3, 4]].mean(axis=1, keepdims=True), xy17[:, 5:]], axis=1)
                score = np.concatenate([score17[:, [3, 4]].min(axis=1, keepdims=True), score17[:, 5:]], axis=1)
                normalized = 2*xy/size[0]-np.array([1, size[1]/size[0]])
                x = np.concatenate([normalized, score[..., None]], axis=-1).astype(np.float32)
                dest.parent.mkdir(parents=True, exist_ok=True)
                partial = dest.with_suffix('.partial.npz')
                np.savez_compressed(partial, x=x, y=y, valid=valid, xy17=xy17, score17=score17,
                                    person_boxes=boxes, person_counts=people, fps=np.float64(meta['fps']))
                partial.replace(dest)
                record = {'video': name, 'frames': frames, 'valid_targets': int(valid.sum()),
                          'total_targets': valid.size, 'mapping': mapping, 'contract_sha256': contract_hash,
                          'video_sha256': hashlib.sha256(content).hexdigest(),
                          'raw_targets_sha256': hashlib.sha256(raw_bytes).hexdigest(),
                          'cache_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
                          'elapsed_seconds': time.perf_counter()-clip_start}
                save(sidecar, record)
                report['completed'].append(record)
            except (torch.cuda.OutOfMemoryError, KeyboardInterrupt):
                raise
            except Exception as error:
                report['failures'].append({'video': name, 'error': f'{type(error).__name__}: {error}'})
                if len(report['failures']) >= 10 and not report['completed']:
                    save(args.output/f'shard_{args.shard}_report.json', report)
                    raise RuntimeError('Ten clips failed before any successful extraction; inspect the pipeline') from error
            report['elapsed_seconds'] = time.perf_counter()-start
            save(args.output/f'shard_{args.shard}_report.json', report)
            print(json.dumps({'shard': args.shard, 'clips_done': len(report['completed']),
                              'failures': len(report['failures']), 'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    report['elapsed_seconds'] = time.perf_counter()-start
    report['accounted_clips'] = len(report['completed'])+len(report['reused'])+len(report['failures'])+len(report['remaining'])
    report['selected_clips'] = len(names)
    save(args.output/f'shard_{args.shard}_report.json', report)
    frontend.pool.shutdown()


if __name__ == '__main__':
    main()
