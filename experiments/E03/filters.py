"""Four causal preprocessing conditions; all coordinates are full-image normalized."""
import numpy as np

CONDITIONS = ('control', 'kalman', 'gate', 'both')


def transition(dt, q):
    a = np.eye(4)
    a[0, 2] = a[1, 3] = dt
    covariance = np.zeros((4, 4))
    for pos, vel in ((0, 2), (1, 3)):
        covariance[pos, pos] = q * dt**3 / 3
        covariance[pos, vel] = covariance[vel, pos] = q * dt**2 / 2
        covariance[vel, vel] = q * dt
    return a, covariance


def trajectory(xy, timestamps, settings, gated):
    n, joints, _ = xy.shape
    output = np.empty_like(xy, dtype=np.float64)
    predicted = np.empty_like(output)
    rejected = np.zeros((n, joints), dtype=bool)
    reset = np.zeros_like(rejected)
    distance = np.zeros((n, joints))
    variance = settings['measurement_std_normalized']**2
    r = np.eye(2) * variance
    h = np.eye(4)[:2]
    identity = np.eye(4)
    state = np.zeros((joints, 4))
    state[:, :2] = xy[0]
    p = np.broadcast_to(np.diag([variance, variance,
        settings['initial_velocity_std']**2, settings['initial_velocity_std']**2]),
        (joints, 4, 4)).copy()
    last_accepted = np.full(joints, timestamps[0])
    output[0] = predicted[0] = xy[0]
    for i in range(1, n):
        dt = timestamps[i] - timestamps[i-1]
        a, q = transition(dt, settings['acceleration_spectral_density'])
        state = state @ a.T
        p = a @ p @ a.T + q
        predicted[i] = state[:, :2]
        residual = xy[i] - state[:, :2]
        s = p[:, :2, :2] + r
        distance[i] = np.einsum('ji,ji->j', residual,
            np.linalg.solve(s, residual[..., None])[..., 0])
        outlier = (distance[i] > settings['gate_mahalanobis_squared']) if gated else np.zeros(joints, bool)
        expired = outlier & (timestamps[i] - last_accepted > settings['max_coast_seconds'] + 1e-9)
        rejected[i] = outlier & ~expired
        reset[i] = expired
        accept = ~outlier
        if np.any(accept):
            gain = np.linalg.solve(s[accept], np.transpose(p[accept, :, :2], (0, 2, 1))).transpose(0, 2, 1)
            state[accept] += np.einsum('jik,jk->ji', gain, residual[accept])
            ih = identity - gain @ h
            # Joseph form preserves covariance symmetry/positive semidefiniteness.
            p[accept] = ih @ p[accept] @ ih.transpose(0, 2, 1) + gain @ r @ gain.transpose(0, 2, 1)
            last_accepted[accept] = timestamps[i]
        if np.any(expired):
            state[expired, :2] = xy[i, expired]
            state[expired, 2:] = 0
            p[expired] = np.diag([variance, variance,
                settings['initial_velocity_std']**2, settings['initial_velocity_std']**2])
            last_accepted[expired] = timestamps[i]
        output[i] = state[:, :2]
    return output, predicted, rejected, reset, distance


def four_conditions(x, timestamps, settings):
    x = np.asarray(x)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3 or len(x) < 2:
        raise ValueError('Expected [frames, joints, x/y/score], with at least two frames')
    if timestamps.shape != (len(x),) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError('Timestamps must be finite and strictly increasing')
    if not np.isfinite(x).all():
        raise ValueError('This bounded pilot requires finite cached detections; missing-input handling is not silently added')
    smooth, _, _, _, _ = trajectory(x[..., :2], timestamps, settings, False)
    both, prediction, reject, reset, distance = trajectory(x[..., :2], timestamps, settings, True)
    outputs = {name: x.copy() for name in CONDITIONS}
    outputs['kalman'][..., :2] = smooth
    outputs['both'][..., :2] = both
    outputs['gate'][..., :2] = np.where(reject[..., None], prediction, x[..., :2])
    for value in outputs.values():
        if not np.array_equal(value[..., 2], x[..., 2]) or not np.isfinite(value).all():
            raise AssertionError('Confidence changed or nonfinite filter output')
    return outputs, {'rejected': reject, 'forced_reset': reset,
                     'mahalanobis_squared': distance}
