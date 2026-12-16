"""Common landmark schema and explicit backend mappings.

Missing backend landmarks are represented by NaN coordinates and zero
confidence.  This makes the comparable subset explicit instead of silently
comparing different skeleton definitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


COMMON_LANDMARKS = (
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)

MEDIAPIPE_INDEX = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15,
    "right_wrist": 16, "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27,
    "right_ankle": 28, "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

COCO17_INDEX = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8, "left_wrist": 9,
    "right_wrist": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15,
    "right_ankle": 16,
}


@dataclass(frozen=True)
class CommonPose:
    xy: np.ndarray
    confidence: np.ndarray
    observed: np.ndarray
    names: tuple[str, ...] = COMMON_LANDMARKS

    def valid_mask(self, minimum_confidence: float = 0.0) -> np.ndarray:
        finite = np.all(np.isfinite(self.xy), axis=1)
        return self.observed & finite & (self.confidence >= minimum_confidence)


def map_to_common(
    xy: np.ndarray,
    confidence: np.ndarray,
    *,
    backend: str,
) -> CommonPose:
    """Map MediaPipe-33 or COCO-17 output to ``physioload_17``."""

    points = np.asarray(xy, dtype=float)
    scores = np.asarray(confidence, dtype=float).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(scores):
        raise ValueError("xy and confidence must have shapes (landmarks, 2) and (landmarks,)")
    normalized = backend.lower().replace("-", "").replace("_", "")
    if normalized == "mediapipe":
        mapping = MEDIAPIPE_INDEX
    elif normalized in {"rtmpose", "coco17", "coco"}:
        mapping = COCO17_INDEX
    else:
        raise ValueError(f"unsupported landmark backend: {backend!r}")

    common_xy = np.full((len(COMMON_LANDMARKS), 2), np.nan, dtype=float)
    common_confidence = np.zeros(len(COMMON_LANDMARKS), dtype=float)
    observed = np.zeros(len(COMMON_LANDMARKS), dtype=bool)
    for destination, name in enumerate(COMMON_LANDMARKS):
        source = mapping.get(name)
        if source is not None and source < len(points):
            common_xy[destination] = points[source]
            common_confidence[destination] = scores[source]
            observed[destination] = True
    return CommonPose(common_xy, common_confidence, observed)


def common_subset(*poses: CommonPose, minimum_confidence: float = 0.0) -> np.ndarray:
    """Return landmarks valid in every supplied pose."""

    if not poses:
        return np.zeros(len(COMMON_LANDMARKS), dtype=bool)
    mask = np.ones(len(COMMON_LANDMARKS), dtype=bool)
    for pose in poses:
        mask &= pose.valid_mask(minimum_confidence)
    return mask
