"""The 13-point skeleton produced by the frozen 2D frontend."""
import numpy as np

JOINTS = [
    'head',
    'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
    'left_hip', 'right_hip',
    'left_knee', 'right_knee',
    'left_ankle', 'right_ankle',
]

_EDGE_INDICES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
                 (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12)]
EDGES = [[JOINTS[a], JOINTS[b]] for a, b in _EDGE_INDICES]

HEAD_DEFINITION = 'ear midpoint'


def coco17_to_13(xy17: np.ndarray, score17: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Head = mean of the two ears (score = the lower ear score); body points 5-16 unchanged.

    Matches the aggregation used to train and evaluate the E02 reconstructor (D25).
    """
    xy13 = np.concatenate([xy17[:, [3, 4]].mean(axis=1, keepdims=True), xy17[:, 5:]], axis=1)
    score13 = np.concatenate([score17[:, [3, 4]].min(axis=1, keepdims=True), score17[:, 5:]], axis=1)
    return xy13, score13
