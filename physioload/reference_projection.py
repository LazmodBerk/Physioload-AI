from pathlib import Path
import json
import re
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

from physioload.landmarks import COMMON_LANDMARKS
from physioload.reference import camera_index_from_name, load_mpi_camera_calibration

KEY = ["image_id", "sample_frame"]
# Anatomical left/right, not image left/right. Fit3D J25 leg convention
# corrected after RGB/overlay review; see docs/reference-review.md.
# Fit3D J25 and MPI-INF-3DHP TRAIN 28 indices are zero-based.
REFERENCE_MAPPING_REVISION = "anatomical_lr_r3"
PREVIOUS_MAPPING_REVISION = "fit3d_lr_r2"
FIT3D_JOINTS = {
    "left_shoulder": 11, "left_elbow": 12, "left_wrist": 13,
    "right_shoulder": 14, "right_elbow": 15, "right_wrist": 16,
    "left_hip": 1, "left_knee": 2, "left_ankle": 3,
    "right_hip": 4, "right_knee": 5, "right_ankle": 6,
}
MPI_JOINTS = {
    "left_shoulder": 9, "left_elbow": 10, "left_wrist": 11,
    "right_shoulder": 14, "right_elbow": 15, "right_wrist": 16,
    # MPI TRAIN 28: anatomical left leg precedes anatomical right leg.
    "left_hip": 18, "left_knee": 19, "left_ankle": 20,
    "right_hip": 23, "right_knee": 24, "right_ankle": 25,
}

def finite_in_frame(xy, width, height):
    return ((xy[..., 0] >= 0) & (xy[..., 0] < width)
            & (xy[..., 1] >= 0) & (xy[..., 1] < height))

@lru_cache(maxsize=2)
def fit_world(path):
    points = np.asarray(json.loads(Path(path).read_text())["joints3d_25"], dtype=float)
    if points.ndim != 3 or points.shape[1:] != (25, 3):
        raise ValueError("invalid_fit3d_j25_shape")
    return points

def project_fit3d(path, camera_path, indices):
    points = fit_world(path)[indices]
    camera = json.loads(Path(camera_path).read_text())
    extrinsics = camera["extrinsics"]
    rotation = np.asarray(extrinsics["R"], dtype=float).reshape(3, 3)
    center = np.asarray(extrinsics["T"], dtype=float).reshape(3)
    intrinsics = camera["intrinsics_w_distortion"]
    focal = np.asarray(intrinsics["f"], dtype=float).reshape(2)
    principal = np.asarray(intrinsics["c"], dtype=float).reshape(2)
    radial = np.asarray(intrinsics["k"], dtype=float).reshape(3)
    tangent = np.asarray(intrinsics["p"], dtype=float).reshape(2)[::-1]
    if (not np.all(np.isfinite(np.r_[rotation.ravel(), center, focal, principal, radial, tangent]))
            or np.any(focal <= 0) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=0.01)
            or not np.isclose(np.linalg.det(rotation), 1, atol=0.01)):
        raise ValueError("invalid_fit3d_camera_parameters")
    in_camera = (points - center) @ rotation.T
    depth = in_camera[..., 2]
    x = np.divide(in_camera[..., :2], depth[..., None],
                  out=np.full_like(in_camera[..., :2], np.nan), where=depth[..., None] > 0)
    # Fit3D yayıncı kodundaki lens modeli, ham RGB görüntü düzlemi için.
    r2 = np.sum(x ** 2, axis=-1)
    radial_scale = 1 + radial[0] * r2 + radial[1] * r2 ** 2 + radial[2] * r2 ** 3
    xy = focal * (x * (radial_scale + x @ tangent)[..., None] + r2[..., None] * tangent) + principal
    return xy, np.full(len(indices), np.nan)

@lru_cache(maxsize=1)
def mpi_annotations(path):
    return loadmat(path, variable_names=["annot2", "annot3"])

def project_mpi(path, camera_path, camera_id, indices, maximum_error):
    camera_index = camera_index_from_name(camera_id)
    data = mpi_annotations(path)
    # annot3 kamera koordinatındadır. İç parametrelerle aynı kameranın
    # annot2 piksel değerlerine izdüşüm denetlenir.
    xyz = np.asarray(data["annot3"].reshape(-1)[camera_index], dtype=float).reshape(-1, 28, 3)[indices]
    annotated = np.asarray(data["annot2"].reshape(-1)[camera_index], dtype=float).reshape(-1, 28, 2)[indices]
    camera = load_mpi_camera_calibration(camera_path, camera_index=camera_index)
    if np.any(np.diag(camera.intrinsic) <= 0):
        raise ValueError("invalid_mpi_camera_intrinsics")
    projected = xyz @ camera.intrinsic.T
    depth = xyz[..., 2]
    xy = np.divide(projected[..., :2], projected[..., 2, None],
                  out=np.full_like(projected[..., :2], np.nan),
                  where=(depth[..., None] > 0) & (projected[..., 2, None] != 0))
    error = np.linalg.norm(xy - annotated, axis=-1)
    error[:, sorted(set(range(28)) - set(MPI_JOINTS.values()))] = np.nan
    median = pd.DataFrame(error).median(axis=1).to_numpy()
    xy[~np.isfinite(error) | (error > maximum_error)] = np.nan
    return xy, median

def reference_length(sample):
    if sample.dataset == "Fit3D":
        return len(fit_world(sample.reference_path))
    camera = camera_index_from_name(sample.camera_id)
    payload = mpi_annotations(sample.reference_path)
    return min(len(payload[key].reshape(-1)[camera]) for key in ("annot2", "annot3"))