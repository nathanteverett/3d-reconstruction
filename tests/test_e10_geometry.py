"""Check the coordinate convention and missing-root behavior, independent of data."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('e10_geometry', Path(__file__).resolve().parents[1] / 'experiments/E10/target_geometry.py')
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


class GeometryTests(unittest.TestCase):
    def example(self):
        names = ['L_Tragion', 'R_Tragion'] + [f'body{i}' for i in range(12)]
        raw = np.arange(42, dtype=np.float64).reshape(1, 14, 3)
        raw[..., 2] = -1000
        meta = dict(keypoint_name=names, source_start_frame=0, source_end_frame=0,
                    video_width=100, video_height=80, type='fs', cam='camera')
        cameras = {'camera': {'extrinsic_matrix': np.eye(3), 'xyz': [0, 0, 0],
                              'affine_intrinsics_matrix': [[100, 0, 50], [0, 100, 40], [0, 0, 1]]}}
        rig = {'COCO': {str(i+5): [f'body{i}'] for i in range(12)}}
        return raw, meta, cameras, rig

    def test_rotation_preserves_depth_distances_and_hip_root(self):
        raw, meta, cameras, rig = self.example()
        y, valid, uv, _ = geometry.construct_targets(raw, meta, cameras, rig, (100, 80))
        meta['rotation_ccw_90'] = True
        turned, turned_valid, turned_uv, _ = geometry.construct_targets(raw, meta, cameras, rig, (80, 100))
        np.testing.assert_allclose(turned, np.stack([y[..., 1], -y[..., 0], y[..., 2]], axis=-1))
        np.testing.assert_allclose(turned_uv, np.stack([uv[..., 1], 100-uv[..., 0]], axis=-1))
        np.testing.assert_allclose(np.linalg.norm(turned, axis=-1), np.linalg.norm(y, axis=-1))
        np.testing.assert_allclose(turned[:, [7, 8]].mean(axis=1), 0, atol=1e-7)
        np.testing.assert_array_equal(valid, turned_valid)

    def test_missing_head_does_not_mask_body_but_missing_hip_masks_frame(self):
        raw, meta, cameras, rig = self.example()
        raw[:, 0] = np.nan
        y, valid, _, _ = geometry.construct_targets(raw, meta, cameras, rig, (100, 80))
        self.assertFalse(valid[0, 0])
        self.assertTrue(valid[0, 1:].all())
        self.assertTrue(np.isnan(y[0, 0]).all())
        raw[:, 8] = np.nan  # raw body6 maps to output left hip (joint 7).
        _, valid, _, _ = geometry.construct_targets(raw, meta, cameras, rig, (100, 80))
        self.assertFalse(valid.any())


if __name__ == '__main__':
    unittest.main()
