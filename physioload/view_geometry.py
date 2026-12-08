"""Reference-assisted view geometry for the engineering pilot only.

This is a torso-plane proxy, not a per-joint anatomical plane or a monocular
camera-angle estimate. Never use it in independent inference or main testing.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

REFERENCE_VIEW_SOURCE = "reference_3d_torso_pilot_only"
VIEW_BASIS = "camera_to_torso_ray_vs_reviewed_torso_plane_normal_v1"


def torso_view_deviation(shoulders_hips, view):
    """Return acute angle (degrees) to the labelled plane normal in camera XYZ.

    Input order: left shoulder, right shoulder, left hip, right hip. Camera
    origin is zero, positive z is in front of the camera. Front/back are the
    frontal plane; side is the sagittal plane. No canonical oblique angle.
    """
    p = np.asarray(shoulders_hips, dtype=float)
    if view not in {"front", "back", "side"}:
        raise ValueError("no_canonical_view_plane")
    if p.shape != (4, 3) or not np.isfinite(p).all() or (p[:, 2] <= 0).any():
        raise ValueError("invalid_camera_torso_points")
    lateral = ((p[1] - p[0]) + (p[3] - p[2])) / 2
    up = (p[0] + p[1] - p[2] - p[3]) / 2
    a, b = np.linalg.norm(lateral), np.linalg.norm(up)
    if min(a, b) <= 1e-12:
        raise ValueError("degenerate_torso_axes")
    up = up / b
    lateral = lateral - np.dot(lateral, up) * up
    norm = np.linalg.norm(lateral)
    if norm / a < 1e-3:
        raise ValueError("degenerate_torso_plane")
    lateral /= norm
    normal = lateral if view == "side" else np.cross(lateral, up)
    ray = p.mean(axis=0)
    ray_norm = np.linalg.norm(ray)
    if ray_norm <= 1e-12:
        raise ValueError("degenerate_camera_ray")
    cosine = abs(float(np.dot(normal, ray / ray_norm)))
    return float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))


def reference_torso_view_deviation(row):
    """Read exact r3 raw reference at the reviewed frame in camera coordinates."""
    from physioload.reference_projection import (
        FIT3D_JOINTS, MPI_JOINTS, fit_world, mpi_annotations,
    )
    from physioload.reference import camera_index_from_name

    frame = int(row.sample_frame)
    if frame < 0:
        raise ValueError("negative_reference_frame")
    if row.dataset == "Fit3D":
        mapping = FIT3D_JOINTS
        camera = json.loads(Path(row.camera_path).read_text())
        extrinsics = camera["extrinsics"]
        rotation = np.asarray(extrinsics["R"], dtype=float).reshape(3, 3)
        center = np.asarray(extrinsics["T"], dtype=float).reshape(3)
        if (not np.isfinite(rotation).all() or not np.isfinite(center).all()
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=0.01)
                or not np.isclose(np.linalg.det(rotation), 1, atol=0.01)):
            raise ValueError("invalid_fit3d_camera_extrinsics")
        xyz = (fit_world(row.reference_path)[frame] - center) @ rotation.T
    elif row.dataset == "MPI-INF-3DHP":
        mapping = MPI_JOINTS
        camera_index = camera_index_from_name(row.camera_id)
        # annot3 is already camera-coordinate XYZ, as in project_mpi.
        xyz = np.asarray(mpi_annotations(row.reference_path)["annot3"].reshape(-1)[camera_index],
                         dtype=float).reshape(-1, 28, 3)[frame]
    else:
        raise ValueError("unsupported_reference_dataset")
    indices = [mapping[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    return torso_view_deviation(xyz[indices], row.view_label)
