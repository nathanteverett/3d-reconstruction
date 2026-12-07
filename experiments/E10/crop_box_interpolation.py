"""Bounded, bracketed linear interpolation of detector boxes for a review trial."""
import numpy as np


def interpolate_boxes(boxes, missing, max_gap=8):
    boxes = np.asarray(boxes)
    missing = np.asarray(missing, dtype=bool)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or missing.shape != (len(boxes),):
        raise ValueError('Expected [frames,4] xyxy boxes and a frame mask')
    if max_gap < 1:
        raise ValueError('Maximum gap must be positive')
    valid = boxes[~missing]
    if not np.isfinite(valid).all() or not ((valid[:, 2:]-valid[:, :2]) > 0).all():
        raise ValueError('Observed boxes must be finite and have positive dimensions')
    result = boxes.copy()
    indices = np.flatnonzero(missing)
    runs = []
    if len(indices):
        for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
            first, last = int(group[0]), int(group[-1])
            left, right = first-1, last+1
            if len(group) > max_gap or left < 0 or right >= len(boxes):
                raise ValueError('Refusing a long or unbracketed gap')
            alpha = (group-left)/(right-left)
            result[group] = boxes[left]+alpha[:, None]*(boxes[right]-boxes[left])
            runs.append({'first': first, 'last': last, 'left': left, 'right': right,
                         'frames': len(group)})
    if not np.isfinite(result).all() or not ((result[:, 2:]-result[:, :2]) > 0).all():
        raise ValueError('Interpolated boxes are invalid')
    if not np.array_equal(result[~missing], boxes[~missing]):
        raise AssertionError('Interpolation modified an observed box')
    return result, runs
