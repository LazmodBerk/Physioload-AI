"""Static-frame selection from real image or landmark sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


POSTURE_LANDMARKS = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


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


def normalized_posture_descriptor(
    xy: np.ndarray,
    observed: np.ndarray,
    names: tuple[str, ...],
) -> np.ndarray:
    """Return a translation/scale-normalized 2D posture descriptor.

    The descriptor is image-derived and carries no semantic posture claim.
    Missing landmarks remain NaN so multiple pose backends can be combined
    without fabricating unobserved coordinates.
    """

    points = np.asarray(xy, dtype=float)
    mask = np.asarray(observed, dtype=bool).reshape(-1)
    if points.shape != (len(names), 2) or len(mask) != len(names):
        raise ValueError("xy, observed and names must describe the same landmarks")
    lookup = {name: index for index, name in enumerate(names)}
    selected = np.full((len(POSTURE_LANDMARKS), 2), np.nan, dtype=float)
    selected_mask = np.zeros(len(POSTURE_LANDMARKS), dtype=bool)
    for destination, name in enumerate(POSTURE_LANDMARKS):
        source = lookup.get(name)
        if source is not None and mask[source] and np.all(np.isfinite(points[source])):
            selected[destination] = points[source]
            selected_mask[destination] = True
    if np.sum(selected_mask) < 6:
        raise ValueError("at least six observed common landmarks are required")

    def midpoint(left: str, right: str) -> np.ndarray | None:
        indices = [POSTURE_LANDMARKS.index(left), POSTURE_LANDMARKS.index(right)]
        return np.mean(selected[indices], axis=0) if np.all(selected_mask[indices]) else None

    hip_mid = midpoint("left_hip", "right_hip")
    shoulder_mid = midpoint("left_shoulder", "right_shoulder")
    center = hip_mid if hip_mid is not None else np.nanmean(selected, axis=0)
    if hip_mid is not None and shoulder_mid is not None:
        scale = float(np.linalg.norm(shoulder_mid - hip_mid))
    else:
        scale = float(np.sqrt(np.nanmean(np.sum((selected - center) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("posture normalization scale is undefined")
    return ((selected - center) / scale).reshape(-1)


def cluster_posture_descriptors(
    descriptors: np.ndarray,
    *,
    groups: int = 3,
    seed: int = 42,
    minimum_group_size: int = 2,
) -> np.ndarray:
    """Cluster real posture descriptors into deterministic geometry groups."""

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    values = np.asarray(descriptors, dtype=float)
    if values.ndim != 2 or groups < 2 or len(values) < groups * minimum_group_size:
        raise ValueError("insufficient posture descriptors for requested groups")
    usable_columns = np.any(np.isfinite(values), axis=0)
    if not np.any(usable_columns):
        raise ValueError("posture descriptors contain no finite features")
    values = values[:, usable_columns]
    valid_fraction = np.mean(np.isfinite(values), axis=1)
    if np.any(valid_fraction < 0.60):
        raise ValueError("a posture descriptor has insufficient observed landmarks")
    medians = np.nanmedian(values, axis=0)
    row_indices, column_indices = np.where(~np.isfinite(values))
    values[row_indices, column_indices] = medians[column_indices]
    scaled = StandardScaler().fit_transform(values)
    model = KMeans(n_clusters=groups, random_state=seed, n_init=20).fit(scaled)
    if len(np.unique(model.labels_)) != groups:
        raise RuntimeError("three distinct geometry groups could not be formed")
    counts = np.bincount(model.labels_, minlength=groups)
    if np.any(counts < minimum_group_size):
        raise RuntimeError(
            f"posture geometry group is too small: {counts.tolist()}"
        )
    order = sorted(
        range(groups),
        key=lambda index: tuple(np.round(model.cluster_centers_[index], 8)),
    )
    canonical = {original: rank + 1 for rank, original in enumerate(order)}
    return np.asarray([canonical[label] for label in model.labels_], dtype=int)
