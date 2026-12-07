"""Check exact input equality and CPU timing without training or changing processors."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/E01'))
from common import read, save
from transformers import AutoImageProcessor
from preprocess_parallel import preprocess


def main():
    torch.set_num_threads(4)
    pins = read(ROOT / 'experiments/E01/frontend_versions.json')
    processors = {name: AutoImageProcessor.from_pretrained(pin['name'], revision=pin['revision'],
                  local_files_only=True, use_fast=False) for name, pin in pins.items()}
    rows = []
    base = ROOT/'analysis/data_audit_2026-11-30/samples/raw/data/train_set'
    for relative in ['S1/Axel_10_cam_1.mp4', 'S3/Running_0_cam_2.mp4', 'S5/Discus_10_cam_1.mp4']:
        cap = cv2.VideoCapture(str(base/relative))
        images = []
        for _ in range(8):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Short verification clip')
            images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        # Synthetic valid crops test processor equivalence only; never used for inference/training.
        boxes = [[[im.width*.2, im.height*.1, im.width*.5, im.height*.7]] for im in images]
        for name, processor in processors.items():
            crops = boxes if name == 'pose_model' else None
            expected = preprocess(processor, images, boxes=crops)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                actual = preprocess(processor, images, pool, crops)
                if set(expected) != set(actual) or not all(torch.equal(expected[k], actual[k]) for k in expected):
                    raise AssertionError('Parallel preprocessing changed the model input')
                timing = {}
                for label, executor in [('serial', None), ('parallel', pool)]:
                    start = time.perf_counter()
                    for _ in range(4):
                        preprocess(processor, images, executor, crops)
                    timing[label + '_seconds_per_frame'] = (time.perf_counter()-start) / 32
            rows.append({'view': relative, 'processor': name, 'bitwise_equal': True, **timing})
    save(ROOT/'experiments/E10/results/preprocessing_equality_check.json', {'device': 'Mac CPU', 'measurements': rows,
         'scope': 'Eight real frames from each of three training views; pose uses synthetic crops only for equivalence testing.'})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
