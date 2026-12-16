import numpy as np

from physioload.landmarks import COMMON_LANDMARKS, common_subset, map_to_common
from physioload.projection import PinholeCamera, project_world_to_image


def test_backend_mapping_marks_unavailable_coco_feet():
    pose = map_to_common(np.arange(34).reshape(17, 2), np.ones(17), backend="rtmpose")
    assert pose.xy.shape == (17, 2)
    assert not pose.observed[COMMON_LANDMARKS.index("left_heel")]
    assert np.isnan(pose.xy[COMMON_LANDMARKS.index("left_heel")]).all()


def test_common_subset_excludes_missing_backend_points():
    media = map_to_common(np.zeros((33, 2)), np.ones(33), backend="mediapipe")
    coco = map_to_common(np.zeros((17, 2)), np.ones(17), backend="rtmpose")
    mask = common_subset(media, coco)
    assert int(mask.sum()) == 13


def test_pinhole_projection_uses_positive_depth():
    camera = PinholeCamera(np.diag([100.0, 100.0, 1.0]), np.eye(3), np.zeros(3), "c0")
    image, valid = project_world_to_image(np.array([[1.0, 2.0, 10.0], [0.0, 0.0, -1.0]]), camera)
    assert np.allclose(image[0], [10.0, 20.0])
    assert valid.tolist() == [True, False]
    assert np.isnan(image[1]).all()
