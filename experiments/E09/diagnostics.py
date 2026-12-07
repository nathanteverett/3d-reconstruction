"""Unfiltered temporal errors and training-defined diagnostic subsets."""
from collections import defaultdict
import numpy as np


def score(values):
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(observations=0, coordinate_rmse=None, mean_joint_error=None,
                    joint_error_sd=None, p95=None, p99=None)
    return dict(observations=int(len(x)), coordinate_rmse=float(np.sqrt(np.mean(x*x)/3)),
                mean_joint_error=float(x.mean()), joint_error_sd=float(x.std()),
                p95=float(np.percentile(x,95)), p99=float(np.percentile(x,99)))


def fields(x, y, valid, fps):
    y = np.where(valid[..., None], y, np.nan).astype(np.float64)
    pair = valid[1:] & valid[:-1]
    triple = pair[1:] & pair[:-1]
    velocity = np.diff(y,axis=0)*fps
    acceleration = np.diff(y,n=2,axis=0)*fps**2
    return {'velocity':velocity, 'acceleration':acceleration, 'pairs':pair, 'triples':triple,
            'reference_speed':np.linalg.norm(velocity,axis=-1),
            'reference_acceleration':np.linalg.norm(acceleration,axis=-1),
            'input_speed':np.linalg.norm(np.diff(x[...,:2].astype(np.float64),axis=0),axis=-1)*fps}


def errors(pred, y, valid, fps):
    pair = valid[1:] & valid[:-1]
    triple = pair[1:] & pair[:-1]
    residual = pred.astype(np.float64)-np.where(valid[...,None],y,np.nan)
    return (np.where(valid,np.linalg.norm(residual,axis=-1)*1000,np.nan),
            np.where(pair,np.linalg.norm(np.diff(residual,axis=0),axis=-1)*fps*1000,np.nan),
            np.where(triple,np.linalg.norm(np.diff(residual,n=2,axis=0),axis=-1)*fps**2*1000,np.nan))


def spike_events(velocity_error, valid_pairs, fps, threshold):
    """Contiguous joint-specific exceedances; invalid pairs break events."""
    durations = []
    for j in range(valid_pairs.shape[1]):
        above = valid_pairs[:, j] & np.isfinite(velocity_error[:, j]) & (velocity_error[:, j] > threshold)
        edges = np.diff(np.r_[False, above, False].astype(np.int8))
        durations.extend((np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1))/fps)
    return durations, float(valid_pairs.sum()/fps)


class Diagnostics:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.chunks = defaultdict(list)
        self.per_joint = defaultdict(list)
        self.peak_rows = []
        self.frames = self.pairs = self.triples = 0
        self.spike_durations = []
        self.valid_joint_seconds = 0.

    def add(self, pred, x, y, valid, fps):
        f = fields(x,y,valid,fps)
        p,v,a = errors(pred,y,valid,fps)
        for name, value in [('position_mm',p),('velocity_mm_s',v),('acceleration_mm_s2',a)]:
            self.chunks[name].append(value.ravel())
            self.per_joint[name].append(value)
        quad = f['triples'][1:] & f['triples'][:-1]
        raw = pred.astype(np.float64)
        residual = raw-np.where(valid[...,None],y,np.nan)
        for name,value,mask in [
            ('predicted_acceleration_magnitude_mm_s2',np.linalg.norm(np.diff(raw,n=2,axis=0),axis=-1)*fps**2*1000,f['triples']),
            ('predicted_jerk_magnitude_mm_s3',np.linalg.norm(np.diff(raw,n=3,axis=0),axis=-1)*fps**3*1000,quad),
            ('jerk_error_mm_s3',np.linalg.norm(np.diff(residual,n=3,axis=0),axis=-1)*fps**3*1000,quad)]:
            self.chunks[name].append(value[mask])
        if 'velocity_error_spike_mm_s' in self.thresholds:
            durations,seconds = spike_events(v,f['pairs'],fps,self.thresholds['velocity_error_spike_mm_s'])
            self.spike_durations.extend(durations)
            self.valid_joint_seconds += seconds
        high_input = f['input_speed'] > self.thresholds['input_speed_p99']
        fast = f['reference_speed'] > self.thresholds['reference_speed_p95']
        for key, mask in [('high_input_jump',high_input),('fast_reference_motion',fast)]:
            self.chunks[key+'/velocity_mm_s'].append(v[mask])
            endpoints = np.zeros_like(valid)
            endpoints[1:] |= mask; endpoints[:-1] |= mask
            self.chunks[key+'/position_mm'].append(p[endpoints])
        pred_speed = np.linalg.norm(np.diff(pred,axis=0)*fps,axis=-1)
        self.chunks['speed_bias_mm_s'].append(((pred_speed-f['reference_speed'])*1000)[f['pairs']])
        self.chunks['fast_speed_bias_mm_s'].append(((pred_speed-f['reference_speed'])*1000)[fast & f['pairs']])
        self.frames += int(valid.sum()); self.pairs += int(f['pairs'].sum()); self.triples += int(f['triples'].sum())
        for joint in range(valid.shape[1]):
            speeds = f['reference_speed'][:,joint]
            if not np.isfinite(speeds).any(): continue
            peak = int(np.nanargmax(speeds))
            if speeds[peak] <= self.thresholds['reference_speed_p95']: continue
            lo,hi = max(0,peak-3),min(len(speeds),peak+4)
            # A diagnostic near the reference peak, not a claim of causal lag.
            candidates = np.arange(lo,hi)[f['pairs'][lo:hi,joint]]
            predicted_peak = int(candidates[np.argmax(pred_speed[candidates,joint])])
            self.peak_rows.append((float((predicted_peak-peak)/fps),
                                   float(pred_speed[predicted_peak,joint]/speeds[peak])))

    def result(self):
        output = {k:score(np.concatenate(v)) for k,v in self.chunks.items() if 'bias' not in k}
        for k in ['speed_bias_mm_s','fast_speed_bias_mm_s']:
            value = np.concatenate(self.chunks[k])
            output[k] = {'observations':int(len(value)), 'mean':float(value.mean()) if len(value) else None}
        peaks = np.asarray(self.peak_rows)
        output['fast_peak_diagnostic'] = {'observations':len(peaks),
            'mean_signed_offset_s':float(peaks[:,0].mean()) if len(peaks) else None,
            'mean_absolute_offset_s':float(np.abs(peaks[:,0]).mean()) if len(peaks) else None,
            'median_local_peak_speed_ratio':float(np.median(peaks[:,1])) if len(peaks) else None,
            'search_radius_frames':3, 'definition':'One maximum reference-speed event per joint/clip above train P95; nearby predicted maximum within +/-3 frames. Diagnostic only; periodic/multiple peaks can be ambiguous.'}
        output['coverage'] = {'valid_joints':self.frames,'valid_pairs':self.pairs,'valid_triples':self.triples}
        output['per_joint'] = {family:{str(j):score(values[:,j]) for j in range(values.shape[1])}
                               for family,parts in self.per_joint.items()
                               for values in [np.concatenate(parts,axis=0)]}
        output['thresholds'] = self.thresholds
        if 'velocity_error_spike_mm_s' in self.thresholds:
            ds = np.asarray(self.spike_durations)
            output['velocity_error_spikes'] = {
                'events':len(ds), 'valid_joint_seconds':self.valid_joint_seconds,
                'events_per_joint_minute':float(len(ds)*60/self.valid_joint_seconds) if self.valid_joint_seconds else None,
                'fraction_valid_time_above_threshold':float(ds.sum()/self.valid_joint_seconds) if self.valid_joint_seconds else None,
                'median_duration_s':float(np.median(ds)) if len(ds) else 0.,
                'p95_duration_s':float(np.percentile(ds,95)) if len(ds) else 0.,
                'threshold_mm_s':self.thresholds['velocity_error_spike_mm_s'],
                'definition':'Contiguous above-threshold Euclidean velocity-error intervals per joint, within clips. Gaps break events. Fixed E05 training-sample P99; not verified occlusions.'}
        output['magnitude_warning'] = {'definition':'Predicted acceleration/jerk magnitudes are smoothness diagnostics, not reference errors. A stationary prediction can score well. score.coordinate_rmse is coordinate RMS for magnitude families; derivative errors can be inflated by label artifacts.'}
        return output
