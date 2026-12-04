"""Static-frame selection from real image or landmark sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StaticSelection:
    frame_indices: np.ndarray
    activity: np.ndarray
    threshold: float
    window: int


def landmark_activity(keypoints_xy: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Median inter-frame landmark displacement in pixels."""

    points = np.asarray(keypoints_xy, dtype=float)
    if points.ndim != 3 or points.shape[2] != 2 or len(points) < 2:
        raise ValueError("keypoints_xy must have shape (frames>=2, landmarks, 2)")
    finite = np.all(np.isfinite(points), axis=2)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != finite.shape:
            raise ValueError("valid mask must have shape (frames, landmarks)")
        finite &= mask
    displacement = np.linalg.norm(np.diff(points, axis=0), axis=2)
    pair_valid = finite[1:] & finite[:-1]
    displacement[~pair_valid] = np.nan
    activity = np.nanmedian(displacement, axis=1)
    activity = np.concatenate(([np.nan], activity))
    return activity


def select_static_frames(
    activity: np.ndarray,
    *,
    frame_indices: np.ndarray | None = None,
    window: int = 5,
    quantile: float = 0.25,
    minimum_valid_fraction: float = 0.6,
) -> StaticSelection:
    values = np.asarray(activity, dtype=float).reshape(-1)
    indices = np.arange(len(values)) if frame_indices is None else np.asarray(frame_indices)
    if len(indices) != len(values) or window < 1 or window > len(values):
        raise ValueError("invalid indices or rolling window")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    rolling = np.full(len(values), np.nan, dtype=float)
    half = window // 2
    for center in range(half, len(values) - (window - half - 1)):
        chunk = values[center - half : center - half + window]
        if np.mean(np.isfinite(chunk)) >= minimum_valid_fraction:
            rolling[center] = float(np.nanmean(chunk))
    if not np.any(np.isfinite(rolling)):
        raise ValueError("no valid activity window")
    threshold = float(np.nanquantile(rolling, quantile))
    selected = indices[np.isfinite(rolling) & (rolling <= threshold)]
    return StaticSelection(selected, rolling, threshold, window)
