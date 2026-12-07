"""Map release landmarks to the agreed 13 targets in displayed camera axes."""
import numpy as np


def construct_targets(raw, meta, cameras, rig, decoded_size):
    """Keep missing labels masked; rotate camera axes with a rotated video view."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[1:] != (len(meta['keypoint_name']), 3):
        raise ValueError('Raw landmark array and metadata shape disagree')
    frames = meta['source_end_frame'] - meta['source_start_frame'] + 1
    if len(raw) != frames:
        raise ValueError('Raw target and source-range frame counts disagree')
    rotated = bool(meta.get('rotation_ccw_90', False))
    expected_size = (meta['video_height'], meta['video_width']) if rotated else (meta['video_width'], meta['video_height'])
    if tuple(decoded_size) != expected_size:
        raise ValueError('Decoded image size and recorded rotation disagree')
    body = rig['COCO_RM' if meta['type'] == 'rm' else 'COCO']
    mapping = [['L_Tragion', 'R_Tragion']] + [body[str(i)] for i in range(5, 17)]
    indices = [[meta['keypoint_name'].index(name) for name in group] for group in mapping]
    world = np.stack([raw[:, group].mean(axis=1) for group in indices], axis=1)
    calibration = cameras[meta['cam']]
    rotation = np.asarray(calibration['extrinsic_matrix'], dtype=np.float64).copy()
    rotation[1:] *= -1
    camera = (world - np.asarray(calibration['xyz'])) @ rotation.T
    intrinsic = np.asarray(calibration['affine_intrinsics_matrix'])
    with np.errstate(divide='ignore', invalid='ignore'):
        projected = camera[..., :2] / camera[..., 2:] * [intrinsic[0, 0], intrinsic[1, 1]] + [intrinsic[0, 2], intrinsic[1, 2]]
    if rotated:
        # The release rotates pixels (u,v) -> (v,W-u). Match x-right/y-down axes.
        camera = np.stack([camera[..., 1], -camera[..., 0], camera[..., 2]], axis=-1)
        projected = np.stack([projected[..., 1], meta['video_width'] - projected[..., 0]], axis=-1)
    valid = np.isfinite(camera).all(axis=-1) & (camera[..., 2] > 0)
    valid &= valid[:, [7, 8]].all(axis=1, keepdims=True)
    root = camera[:, [7, 8]].mean(axis=1, keepdims=True)
    targets = ((camera - root) / 1000).astype(np.float32)
    targets[~valid] = np.nan
    return targets, valid, projected, mapping
