"""Reproducible coordinate bursts; never reads target coordinates or edits scores."""
import hashlib
import numpy as np


def torso_scale(x):
    shoulder = x[:, [1, 2], :2].mean(axis=1)
    hip = x[:, [7, 8], :2].mean(axis=1)
    return float(np.median(np.linalg.norm(shoulder - hip, axis=-1)))


def corrupt(x, fps, settings, rng, probability):
    """One coherent displacement in a copied sequence; half-open frame interval."""
    if x.ndim != 3 or x.shape[1:] != (13, 3) or not np.isfinite(x).all():
        raise ValueError('Expected finite [T,13,3] observations')
    if fps <= 0 or not np.isfinite(fps) or not 0 <= probability <= 1:
        raise ValueError('Invalid timing/probability')
    out = x.copy()
    if rng.random() >= probability:
        return out, None
    scale = torso_scale(x)
    if scale <= 1e-6:
        return out, {'skipped_degenerate_torso': True}
    duration = float(rng.uniform(*settings['duration_seconds']))
    length = min(len(x), max(1, int(round(duration * fps))))
    start = int(rng.integers(0, len(x) - length + 1))
    joint = int(rng.choice(settings['joints']))
    radius = float(rng.uniform(*settings['offset_torso_lengths']))
    angle = float(rng.uniform(0, 2 * np.pi))
    delta = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32) * (scale * radius)
    out[start:start+length, joint, :2] += delta
    return out, {'joint': joint, 'start': start, 'stop': start+length,
                 'duration_seconds': length/fps, 'offset_torso_lengths': radius,
                 'torso_scale_normalized': scale, 'delta_normalized': delta.tolist()}


def training_batch(batch, fps, window_ids, epoch, settings):
    x, y, valid = batch
    if len(x) != len(fps) or len(x) != len(window_ids):
        raise ValueError('Batch identity mismatch')
    augmented = np.empty_like(x)
    events = []
    for i, (rate, identity) in enumerate(zip(fps, window_ids)):
        # Separate stateless RNG: independent of batching, shuffle/model RNG,
        # resume position and the number of calls made before this example.
        rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], epoch, int(identity)]))
        augmented[i], event = corrupt(x[i], rate, settings, rng, settings['window_probability'])
        events.append(event)
    return (augmented, y, valid), events


def challenge_clip(x, fps, video_id, settings, challenge):
    digest = hashlib.sha256(video_id.encode()).digest()
    words = np.frombuffer(digest[:16], dtype='<u4').astype(np.uint64).tolist()
    rng = np.random.default_rng(np.random.SeedSequence([challenge['seed'], *words]))
    config = {**settings, **{k: challenge[k] for k in ['duration_seconds', 'offset_torso_lengths']}}
    return corrupt(x, fps, config, rng, 1.0)


def event_masks(frames, event, fps, recovery_seconds):
    affected = np.zeros((frames, 13), dtype=bool)
    recovery = np.zeros_like(affected)
    if event and not event.get('skipped_degenerate_torso'):
        a, b, joint = event['start'], event['stop'], event['joint']
        affected[a:b, joint] = True
        recovery[b:min(frames, b+int(round(recovery_seconds*fps))), joint] = True
    return {'affected': affected, 'unaffected': ~affected, 'recovery': recovery}
