"""Learning-rate schedule and unique-frame evaluation for the full-data baseline."""
from collections import defaultdict
import math

import numpy as np
import torch


def learning_rate(update, total_updates, warmup_updates, peak, minimum):
    """One-based update: linear rise to peak, then one cosine decay to minimum."""
    if not (0 < warmup_updates < total_updates and 1 <= update <= total_updates
            and 0 < minimum < peak):
        raise ValueError('Invalid warmup/cosine configuration or update')
    if update <= warmup_updates:
        return peak*update/warmup_updates
    progress = (update-warmup_updates)/(total_updates-warmup_updates)
    return minimum+(peak-minimum)*.5*(1+math.cos(math.pi*progress))


def add_predictions(accumulated, counts, starts, prediction):
    for start, value in zip(starts, prediction):
        accumulated[start:start+len(value)] += value
        counts[start:start+len(value)] += 1


def score_prediction(prediction, target, valid):
    error = np.where(valid[..., None], prediction-np.nan_to_num(target), 0.)
    joint_sse = np.sum(error.astype(np.float64)**2, axis=(0, 2))
    joint_counts = valid.sum(axis=0)*3
    if not joint_counts.sum():
        raise ValueError('Evaluation clip has no valid target coordinates')
    return joint_sse, joint_counts


def metrics_from_sums(sse, counts):
    if counts.sum() <= 0:
        raise ValueError('No metric denominator')
    joint = np.sqrt(np.divide(sse, counts, out=np.full_like(sse, np.nan), where=counts > 0))*1000
    return {'coordinate_rmse_mm': float(np.sqrt(sse.sum()/counts.sum())*1000),
            'per_joint_coordinate_rmse_mm': [float(v) if np.isfinite(v) else None for v in joint],
            'valid_coordinates': int(counts.sum())}


@torch.no_grad()
def evaluate(model, cache, records, batch_size, device, progress=None):
    """Average all stride-one window predictions, then score each source frame once."""
    was_training = model.training
    model.eval()
    total_sse, total_counts = np.zeros(13), np.zeros(13, dtype=np.int64)
    actions = defaultdict(lambda: [np.zeros(13), np.zeros(13, dtype=np.int64), 0])
    groups = defaultdict(lambda: [np.zeros(13), np.zeros(13, dtype=np.int64)])
    frames = windows = 0
    try:
        for clip_index, record in enumerate(records):
            x, y, valid = cache.load(record['video'])
            count = len(x)-cache.context+1
            accumulated = np.zeros(y.shape, dtype=np.float64)
            coverage = np.zeros(len(x), dtype=np.int64)
            for offset in range(0, count, batch_size):
                starts = list(range(offset, min(count, offset+batch_size)))
                bx = np.stack([x[start:start+cache.context] for start in starts])
                prediction = model(torch.from_numpy(bx).to(device)).cpu().numpy()
                if not np.isfinite(prediction).all():
                    raise FloatingPointError('Nonfinite evaluation prediction')
                add_predictions(accumulated, coverage, starts, prediction)
            if np.any(coverage == 0):
                raise ValueError('Evaluation omitted source frames')
            prediction = accumulated/coverage[:, None, None]
            sse, coordinates = score_prediction(prediction, y, valid)
            total_sse += sse
            total_counts += coordinates
            action = actions[record['action']]
            action[0] += sse; action[1] += coordinates; action[2] += len(x)
            group = groups[record['group']]
            group[0] += sse; group[1] += coordinates
            frames += len(x); windows += count
            if progress and ((clip_index+1) % 100 == 0 or clip_index+1 == len(records)):
                progress(clip_index+1, len(records))
        result = metrics_from_sums(total_sse, total_counts)
        result.update(clips=len(records), frames=frames, windows=windows,
            per_action={k: {**metrics_from_sums(v[0], v[1]), 'frames': v[2]} for k, v in sorted(actions.items())},
            mean_recording_group_rmse_mm=float(np.mean([metrics_from_sums(v[0], v[1])['coordinate_rmse_mm'] for v in groups.values()])))
        result['mean_action_rmse_mm'] = float(np.mean([a['coordinate_rmse_mm'] for a in result['per_action'].values()]))
        return result
    finally:
        model.train(was_training)
