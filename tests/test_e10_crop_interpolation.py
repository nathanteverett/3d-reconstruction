import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/E10'))
from crop_box_interpolation import interpolate_boxes


class InterpolationTests(unittest.TestCase):
    def test_time_weighted_boxes_preserve_observations_and_span_size_changes(self):
        boxes = np.array([[0, 10, 20, 30], [np.nan]*4, [np.nan]*4, [30, 40, 80, 90]], dtype=np.float32)
        result, runs = interpolate_boxes(boxes, [False, True, True, False])
        np.testing.assert_allclose(result, [[0, 10, 20, 30], [10, 20, 40, 50],
                                           [20, 30, 60, 70], [30, 40, 80, 90]])
        np.testing.assert_array_equal(result[[0, 3]], boxes[[0, 3]])
        self.assertEqual(runs, [{'first': 1, 'last': 2, 'left': 0, 'right': 3, 'frames': 2}])

    def test_refuses_edges_long_gaps_and_invalid_endpoints(self):
        boxes = np.tile([1., 2., 10., 20.], (12, 1))
        for mask in [[True]+[False]*11, [False]*11+[True], [False]+[True]*9+[False]*2]:
            with self.assertRaises(ValueError):
                interpolate_boxes(boxes, mask)
        bad = boxes.copy(); bad[0, 2] = -1
        with self.assertRaises(ValueError):
            interpolate_boxes(bad, [False, True]+[False]*10)

    def test_separate_gaps_use_their_own_observed_neighbors(self):
        boxes = np.array([[0,0,10,10], [np.nan]*4, [20,0,30,10], [np.nan]*4, [60,0,70,10]], dtype=float)
        result, runs = interpolate_boxes(boxes, [False,True,False,True,False])
        np.testing.assert_array_equal(result[:, 0], [0,10,20,40,60])
        self.assertEqual(len(runs), 2)


if __name__ == '__main__':
    unittest.main()
