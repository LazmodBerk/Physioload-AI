"""Camera-plane projection for evaluation-only 3D reference landmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    intrinsic: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    camera_id: str = "unknown"

    def __post_init__(self) -> None:
        k = np.asarray(self.intrinsic, dtype=float)
        r = np.asarray(self.rotation, dtype=float)
        t = np.asarray(self.translation, dtype=float).reshape(-1)
        if k.shape != (3, 3) or r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("intrinsic/rotation/translation must be 3x3, 3x3 and length 3")
        if not np.all(np.isfinite(k)) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)):
            raise ValueError("camera parameters must be finite")
        object.__setattr__(self, "intrinsic", k)
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)


def project_world_to_image(points_xyz: np.ndarray, camera: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
    """Project world points and return image coordinates plus positive-depth mask."""

    points = np.asarray(points_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape (landmarks, 3)")
    camera_points = (camera.rotation @ points.T).T + camera.translation
    depth = camera_points[:, 2]
    valid = np.all(np.isfinite(camera_points), axis=1) & (depth > np.finfo(float).eps)
    image = np.full((len(points), 2), np.nan, dtype=float)
    if np.any(valid):
        homogeneous = (camera.intrinsic @ camera_points[valid].T).T
        image[valid] = homogeneous[:, :2] / homogeneous[:, 2, None]
    return image, valid


def projection_reprojection_error(projected_xy: np.ndarray, reference_xy: np.ndarray) -> np.ndarray:
    projected = np.asarray(projected_xy, dtype=float)
    reference = np.asarray(reference_xy, dtype=float)
    if projected.shape != reference.shape or projected.ndim != 2 or projected.shape[1] != 2:
        raise ValueError("projected and reference coordinates must share shape (landmarks, 2)")
    return np.linalg.norm(projected - reference, axis=1)
