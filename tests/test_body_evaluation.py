import unittest

import numpy as np

from reconstruction.evaluation import BodyPoseScorer, hip_center, pa_mpjpe


class BodyEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.random.default_rng(4).normal(size=(8, 12, 3))

    def test_similarity_alignment_and_reflection(self):
        q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
        q[:, -1] *= np.linalg.det(q)
        transformed = 2.5 * (self.pose @ q) + [4, -7, 2]
        np.testing.assert_allclose(pa_mpjpe(transformed, self.pose), 0, atol=1e-14)
        reflected = self.pose * [-1, 1, 1]
        self.assertGreater(pa_mpjpe(reflected, self.pose).min(), .1)

    def test_hip_center_is_independent_of_translation(self):
        np.testing.assert_allclose(hip_center(self.pose), hip_center(self.pose + 8), atol=1e-14)
        np.testing.assert_allclose(hip_center(self.pose)[:, [6, 7]].mean(1), 0, atol=1e-14)

    def test_action_macro_is_not_frame_pooled(self):
        scorer = BodyPoseScorer()
        pred = self.pose.copy(); pred[:, 0, 0] += .012
        for i in range(3):
            scorer.add(str(i), "common", pred, self.pose, np.ones((8, 12), bool), 60)
        scorer.add("rare", "rare", self.pose, self.pose, np.ones((8, 12), bool), 120)
        result = scorer.result()
        self.assertAlmostEqual(result["pooled"]["position_mm"]["mean_joint_error"], .75)
        self.assertAlmostEqual(result["action_macro"]["position_mm"]["mean_joint_error"], .5)
        self.assertEqual(result["pooled"]["velocity_mm_s"]["joint_observations"], 4*7*12)

    def test_native_time_velocity(self):
        scorer = BodyPoseScorer()
        pred = self.pose.copy(); pred[:, 0, 0] += np.arange(8) * .001
        scorer.add("a", "a", pred, self.pose, np.ones((8, 12), bool), 60)
        self.assertAlmostEqual(scorer.result()["pooled"]["velocity_mm_s"]["mean_joint_error"], 5)

    def test_missing_and_degenerate_are_rejected(self):
        valid = np.ones((8, 12), bool); valid[0, 3] = False
        with self.assertRaises(ValueError):
            BodyPoseScorer().add("a", "a", self.pose, self.pose, valid, 60)
        with self.assertRaises(ValueError):
            pa_mpjpe(np.zeros_like(self.pose), self.pose)


if __name__ == "__main__":
    unittest.main()
