"""Matched body-joint evaluation in metric camera XYZ.

Input arrays contain the 12 joints below, in metres. Every frame is scored once,
after any overlap averaging. Missing labels are rejected rather than silently
changing the joint set used for Procrustes alignment or model comparisons.
"""
from collections import defaultdict

import numpy as np


BODY_JOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
E08_BODY_INDICES = tuple(range(1, 13))
H36M_BODY_INDICES = (11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3)


def hip_center(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.ndim != 3 or pose.shape[1:] != (12, 3) or not len(pose):
        raise ValueError("Expected nonempty (frames, 12, 3) metric XYZ")
    if not np.isfinite(pose).all():
        raise ValueError("All 12 shared joints must be finite")
    return pose - pose[:, [6, 7]].mean(axis=1, keepdims=True)


def pa_mpjpe(prediction, target):
    """Per-frame mean joint error after similarity alignment; no reflections.

    Fits translation, one positive scale, and a proper rotation on the 12 body
    joints. The returned error uses the same units as the target. Degenerate
    poses raise an error rather than disappearing from the denominator.
    """
    pred, true = hip_center(prediction), hip_center(target)
    if pred.shape != true.shape:
        raise ValueError("Prediction and target shapes differ")
    pred = pred - pred.mean(axis=1, keepdims=True)
    true = true - true.mean(axis=1, keepdims=True)
    if np.any(np.linalg.matrix_rank(pred) < 2) or np.any(np.linalg.matrix_rank(true) < 2):
        raise ValueError("PA-MPJPE requires at least a noncollinear pose")
    u, singular, vt = np.linalg.svd(pred.transpose(0, 2, 1) @ true)
    sign = np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)
    u[:, :, -1] *= sign[:, None]
    singular[:, -1] *= sign
    rotation = u @ vt
    scale = singular.sum(axis=1) / np.square(pred).sum(axis=(1, 2))
    aligned = scale[:, None, None] * (pred @ rotation)
    return np.linalg.norm(aligned - true, axis=-1).mean(axis=1)


def _statistics(errors):
    errors = np.concatenate(errors).reshape(-1)
    return {
        "coordinate_rmse": float(np.sqrt(np.square(errors).mean() / 3)),
        "mean_joint_error": float(errors.mean()),
        "joint_error_sd": float(errors.std(ddof=0)),
        "p95": float(np.quantile(errors, .95)),
        "p99": float(np.quantile(errors, .99)),
        "joint_observations": int(errors.size),
    }


class BodyPoseScorer:
    """Frame-pooled metrics plus equal-action means of those same metrics.

    Actions are supplied explicitly; unequal clip lengths weight the within-
    action result by frames. Action-macro RMSE is the arithmetic mean of action
    RMSEs, not an RMSE of equally weighted action MSEs. Temporal differences
    use each clip's native fps and never cross recording boundaries.
    """
    def __init__(self):
        self.actions = defaultdict(lambda: defaultdict(list))
        self.clip_ids = set()
        self.clip_rows = []

    def add(self, clip_id, action, prediction, target, valid, fps):
        if clip_id in self.clip_ids or not action:
            raise ValueError("Duplicate clip or missing action")
        pred, true = hip_center(prediction), hip_center(target)
        if pred.shape != true.shape:
            raise ValueError("Prediction and target shapes differ")
        if np.asarray(valid).shape != true.shape[:2] or not np.asarray(valid).all():
            raise ValueError("Matched 12-joint scoring requires all labels valid")
        if len(pred) < 4 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Need >=4 frames and a positive native frame rate")
        errors = {}
        for order, name in enumerate(("position_mm", "velocity_mm_s", "acceleration_mm_s2", "jerk_mm_s3")):
            delta = np.diff(pred - true, n=order, axis=0) * (1000 * fps**order)
            errors[name] = np.linalg.norm(delta, axis=-1)
        errors["pa_mpjpe_mm"] = pa_mpjpe(pred, true) * 1000
        for name, values in errors.items():
            self.actions[action][name].append(values)
        self.clip_ids.add(clip_id)
        self.clip_rows.append({"clip": clip_id, "action": action, "frames": len(pred),
            "mpjpe_mm": float(errors["position_mm"].mean()),
            "coordinate_rmse_mm": float(np.sqrt(np.square(errors["position_mm"]).mean()/3)),
            "pa_mpjpe_mm": float(errors["pa_mpjpe_mm"].mean())})

    @staticmethod
    def _summarize(bucket):
        result = {k: _statistics(v) for k, v in bucket.items() if k != "pa_mpjpe_mm"}
        result["pa_mpjpe_mm"] = float(np.concatenate(bucket["pa_mpjpe_mm"]).mean())
        result["frames"] = int(sum(len(v) for v in bucket["pa_mpjpe_mm"]))
        return result

    def result(self):
        if not self.clip_ids:
            raise ValueError("No clips scored")
        pooled = defaultdict(list)
        per_action = {}
        for action, bucket in sorted(self.actions.items()):
            per_action[action] = self._summarize(bucket)
            for name, values in bucket.items():
                pooled[name].extend(values)
        macro = {"pa_mpjpe_mm": float(np.mean([v["pa_mpjpe_mm"] for v in per_action.values()]))}
        for family in ("position_mm", "velocity_mm_s", "acceleration_mm_s2", "jerk_mm_s3"):
            macro[family] = {metric: float(np.mean([v[family][metric] for v in per_action.values()]))
                for metric in ("coordinate_rmse", "mean_joint_error", "joint_error_sd", "p95", "p99")}
        return {"clips": len(self.clip_ids), "actions": len(per_action),
            "joint_names": list(BODY_JOINTS), "pooled": self._summarize(pooled),
            "action_macro": macro, "per_action": per_action,
            "aggregation": "Unique-frame/joint pooled within each action; arithmetic mean across actions. Macro SD and quantiles are means of action statistics, not pooled SD/quantiles.",
            "alignment": "Hip midpoint independently subtracted from prediction and target. PA-MPJPE alone additionally fits per-frame translation, proper rotation and isotropic scale."}
