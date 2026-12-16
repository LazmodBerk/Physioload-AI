"""Evaluation-only reference readers for supported datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .landmarks import COMMON_LANDMARKS
from .projection import PinholeCamera, project_world_to_image, projection_reprojection_error


# MPI-INF-3DHP 28-joint annotation convention used by the official train set.
# The mapping is explicit so it can be audited or overridden for another release.
MPI28_TO_COMMON = {
    "left_shoulder": 9, "left_elbow": 10, "left_wrist": 11,
    "right_shoulder": 13, "right_elbow": 14, "right_wrist": 15,
    "left_hip": 16, "left_knee": 17, "left_ankle": 18,
    "left_heel": 19, "left_foot_index": 20,
    "right_hip": 21, "right_knee": 22, "right_ankle": 23,
    "right_heel": 24, "right_foot_index": 25,
}


@dataclass(frozen=True)
class ReferenceFrame:
    xy: np.ndarray
    xyz: np.ndarray
    valid_xy: np.ndarray
    valid_xyz: np.ndarray
    source: str
    projection_plane: str


def _camera_array(value, camera_index: int) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        array = np.asarray(array.reshape(-1)[camera_index])
    elif array.ndim >= 3 and array.shape[0] <= 20:
        array = array[camera_index]
    return np.asarray(array, dtype=float)


def _frame_joints(array: np.ndarray, frame_index: int, dimensions: int) -> np.ndarray:
    if frame_index < 0 or frame_index >= len(array):
        raise IndexError(f"reference frame {frame_index} outside 0..{len(array)-1}")
    frame = np.asarray(array[frame_index], dtype=float).reshape(-1, dimensions)
    return frame


def load_mpi_inf_3dhp_reference(
    annotation_path: str | Path,
    *,
    camera_index: int,
    frame_index: int,
    mapping: Mapping[str, int] = MPI28_TO_COMMON,
) -> ReferenceFrame:
    """Read official MPI-INF-3DHP 2D and 3D evaluation-only annotations."""

    from scipy.io import loadmat

    path = Path(annotation_path)
    payload = loadmat(path)
    if "annot2" not in payload or not ({"annot3", "univ_annot3"} & payload.keys()):
        raise ValueError(f"MPI annotation keys not found in {path}")
    xy_source = _frame_joints(_camera_array(payload["annot2"], camera_index), frame_index, 2)
    xyz_key = "univ_annot3" if "univ_annot3" in payload else "annot3"
    xyz_source = _frame_joints(_camera_array(payload[xyz_key], camera_index), frame_index, 3)
    xy = np.full((len(COMMON_LANDMARKS), 2), np.nan)
    xyz = np.full((len(COMMON_LANDMARKS), 3), np.nan)
    for destination, name in enumerate(COMMON_LANDMARKS):
        source = mapping.get(name)
        if source is not None and source < len(xy_source) and source < len(xyz_source):
            xy[destination] = xy_source[source]
            xyz[destination] = xyz_source[source]
    return ReferenceFrame(
        xy=xy,
        xyz=xyz,
        valid_xy=np.all(np.isfinite(xy), axis=1),
        valid_xyz=np.all(np.isfinite(xyz), axis=1),
        source=str(path.resolve()),
        projection_plane=f"MPI-INF-3DHP camera {camera_index} image plane",
    )


def camera_index_from_name(camera_id: str) -> int:
    import re

    match = re.search(r"(\d+)$", str(camera_id))
    if not match:
        raise ValueError(f"camera index not encoded in {camera_id!r}")
    return int(match.group(1))


def load_named_json_reference(path: str | Path, *, frame_index: int = 0) -> ReferenceFrame:
    """Read a named-landmark JSON reference used by Fit3D-style exports.

    Accepted layouts contain ``joint_names``/``names`` and ``joints_2d`` plus
    optional ``joints_3d`` arrays. Arrays may be one frame or frame-major.
    Dataset conversion must preserve the original joint names; positional
    guesses are deliberately rejected.
    """

    import json

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    names = payload.get("joint_names") or payload.get("names")
    xy_value = payload.get("joints_2d") or payload.get("keypoints_2d")
    xyz_value = payload.get("joints_3d") or payload.get("keypoints_3d")
    if not names or xy_value is None:
        raise ValueError(f"named 2D joints not found in {source}")
    xy_source = np.asarray(xy_value, dtype=float)
    xyz_source = np.asarray(xyz_value, dtype=float) if xyz_value is not None else np.full((*xy_source.shape[:-1], 3), np.nan)
    if xy_source.ndim == 3:
        xy_source = xy_source[frame_index]
    if xyz_source.ndim == 3:
        xyz_source = xyz_source[frame_index]
    lookup = {str(name).lower(): index for index, name in enumerate(names)}
    xy = np.full((len(COMMON_LANDMARKS), 2), np.nan)
    xyz = np.full((len(COMMON_LANDMARKS), 3), np.nan)
    for destination, name in enumerate(COMMON_LANDMARKS):
        source_index = lookup.get(name)
        if source_index is not None:
            xy[destination] = xy_source[source_index, :2]
            if source_index < len(xyz_source):
                xyz[destination] = xyz_source[source_index, :3]
    return ReferenceFrame(xy, xyz, np.all(np.isfinite(xy), axis=1), np.all(np.isfinite(xyz), axis=1),
                          str(source.resolve()), "dataset camera image plane")


def load_mpi_camera_calibration(path: str | Path, *, camera_index: int) -> PinholeCamera:
    """Parse an official MPI-INF-3DHP ``camera.calibration`` block."""

    blocks: dict[int, dict[str, list[float]]] = {}
    current: int | None = None
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        fields = raw.strip().split()
        if not fields:
            continue
        key = fields[0].lower()
        if key == "name":
            current = int(fields[1])
            blocks[current] = {}
        elif current is not None:
            try:
                blocks[current][key] = [float(value) for value in fields[1:]]
            except ValueError:
                continue
    if camera_index not in blocks:
        raise KeyError(f"camera {camera_index} missing from {path}")
    block = blocks[camera_index]
    intrinsic_values = block.get("intrinsic", [])
    extrinsic_values = block.get("extrinsic", [])
    if len(intrinsic_values) == 16:
        intrinsic = np.asarray(intrinsic_values).reshape(4, 4)[:3, :3]
    elif len(intrinsic_values) == 9:
        intrinsic = np.asarray(intrinsic_values).reshape(3, 3)
    else:
        raise ValueError("unsupported MPI intrinsic matrix")
    if len(extrinsic_values) == 16:
        extrinsic = np.asarray(extrinsic_values).reshape(4, 4)
    elif len(extrinsic_values) == 12:
        extrinsic = np.vstack([np.asarray(extrinsic_values).reshape(3, 4), [0, 0, 0, 1]])
    else:
        raise ValueError("unsupported MPI extrinsic matrix")
    return PinholeCamera(intrinsic, extrinsic[:3, :3], extrinsic[:3, 3], str(camera_index))


def load_camera_json(path: str | Path, *, camera_id: str | None = None) -> PinholeCamera:
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if camera_id is not None and isinstance(payload, dict) and camera_id in payload:
        payload = payload[camera_id]
    intrinsic = payload.get("intrinsic") or payload.get("K")
    rotation = payload.get("rotation") or payload.get("R")
    translation = payload.get("translation") or payload.get("t")
    if intrinsic is None or rotation is None or translation is None:
        raise ValueError(f"K/R/t camera fields not found in {path}")
    return PinholeCamera(intrinsic, rotation, translation, camera_id or "unknown")


def validated_reference_projection(
    reference: ReferenceFrame,
    camera: PinholeCamera,
    *,
    maximum_median_error_px: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Project 3D reference and verify the camera convention against official 2D."""

    candidates = [(camera, "world_to_camera")]
    inverse_rotation = camera.rotation.T
    inverse_translation = -inverse_rotation @ camera.translation
    candidates.append((PinholeCamera(camera.intrinsic, inverse_rotation, inverse_translation, camera.camera_id), "camera_to_world_inverted"))
    outcomes = []
    for candidate, convention in candidates:
        xy, positive_depth = project_world_to_image(reference.xyz, candidate)
        valid = positive_depth & reference.valid_xyz & reference.valid_xy
        error = projection_reprojection_error(xy[valid], reference.xy[valid]) if np.any(valid) else np.array([np.inf])
        outcomes.append((float(np.median(error)), xy, valid, convention))
    median_error, xy, valid, convention = min(outcomes, key=lambda item: item[0])
    if not np.isfinite(median_error) or median_error > maximum_median_error_px:
        raise ValueError(f"reference projection failed validation: median error={median_error:.3f}px")
    return xy, valid, median_error, convention
