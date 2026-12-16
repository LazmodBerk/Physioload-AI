"""Leakage-safe study protocol helpers for camera and posture strata."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


POSE_TRIPLES = (
    ("left_hip", "left_knee", "left_ankle"),
    ("right_hip", "right_knee", "right_ankle"),
    ("left_shoulder", "left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow", "right_wrist"),
)


def camera_view_label(dataset: str, camera_id: str, explicit_label: Any = None) -> str:
    """Return a traceable view stratum without inventing camera orientation.

    A verified manual label takes precedence.  Otherwise the native camera ID
    is retained as a categorical view.  No viewing angle or plane validity is
    inferred from the ID.
    """

    if isinstance(explicit_label, str) and explicit_label.strip():
        return explicit_label.strip()
    return f"{str(dataset).strip()}::{str(camera_id).strip()}"


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    denominator = float(np.linalg.norm(u) * np.linalg.norm(v))
    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    cosine = float(np.dot(u, v) / denominator)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def assign_reference_geometry_groups(
    frames: pd.DataFrame,
    reference_landmarks: pd.DataFrame,
    *,
    groups: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign anonymous static-posture groups learned from train references.

    Cluster centers and scaling are fitted only on the train split. Validation
    and test samples are assigned to the frozen nearest centers. Existing
    verified semantic labels are preserved. Anonymous groups describe 2-D
    reference geometry and must not be presented as clinical pose classes.
    """

    keys = ["image_id", "sample_frame"]
    required_frames = {*keys, "split", "pose_label"}
    required_reference = {*keys, "landmark", "x", "y", "observed"}
    if missing := required_frames - set(frames):
        raise ValueError(f"frames missing columns: {sorted(missing)}")
    if missing := required_reference - set(reference_landmarks):
        raise ValueError(f"reference landmarks missing columns: {sorted(missing)}")
    if groups < 2:
        raise ValueError("at least two geometry groups are required")

    result = frames.copy()
    unknown = result.pose_label.fillna("").astype(str).str.strip().str.lower().isin(
        {"", "unknown", "unknown_pose", "none", "nan"}
    )
    result["pose_label_source"] = np.where(unknown, "unavailable", "verified_mapping")

    observed = reference_landmarks[
        reference_landmarks.observed.eq(True)
        & np.isfinite(reference_landmarks.x)
        & np.isfinite(reference_landmarks.y)
    ]
    coordinate_rows: list[dict[str, Any]] = []
    for identity, sample in observed.groupby(keys, sort=False):
        points = {
            row.landmark: np.array([row.x, row.y], dtype=float)
            for row in sample.itertuples(index=False)
        }
        values = []
        for triple in POSE_TRIPLES:
            if not all(name in points for name in triple):
                values.append(np.nan)
            else:
                values.append(_angle(*(points[name] for name in triple)))
        coordinate_rows.append(
            {**dict(zip(keys, identity)), **{f"angle_{i}": v for i, v in enumerate(values)}}
        )

    feature_names = [f"angle_{i}" for i in range(len(POSE_TRIPLES))]
    geometry = pd.DataFrame(coordinate_rows)
    if geometry.empty:
        return result, {
            "status": "insufficient_train_reference_geometry",
            "groups": groups,
            "seed": seed,
            "features": feature_names,
        }
    geometry = geometry.merge(result[keys + ["split", "subject_id"]], on=keys, validate="one_to_one")
    complete = geometry[feature_names].notna().all(axis=1)
    train = geometry[complete & geometry.split.eq("train")].copy()
    unique_train = train[feature_names].drop_duplicates()
    if len(train) < groups or len(unique_train) < groups:
        return result, {
            "status": "insufficient_train_reference_geometry",
            "groups": groups,
            "seed": seed,
            "features": feature_names,
            "train_samples": int(len(train)),
            "train_subjects": int(train.subject_id.nunique()),
        }

    scaler = StandardScaler().fit(train[feature_names])
    model = KMeans(n_clusters=groups, random_state=seed, n_init=20).fit(
        scaler.transform(train[feature_names])
    )
    centers_degrees = scaler.inverse_transform(model.cluster_centers_)
    order = sorted(range(groups), key=lambda i: tuple(centers_degrees[i]))
    stable_group = {cluster: rank + 1 for rank, cluster in enumerate(order)}

    eligible = geometry[complete].copy()
    eligible["geometry_cluster"] = model.predict(scaler.transform(eligible[feature_names]))
    eligible["automatic_pose_label"] = eligible.geometry_cluster.map(
        lambda cluster: f"geometry_group_{stable_group[int(cluster)]}"
    )
    labels = eligible[keys + ["automatic_pose_label"]]
    result = result.merge(labels, on=keys, how="left", validate="one_to_one")
    fill = unknown & result.automatic_pose_label.notna()
    result.loc[fill, "pose_label"] = result.loc[fill, "automatic_pose_label"]
    result.loc[fill, "pose_label_source"] = "train_reference_geometry"
    result = result.drop(columns="automatic_pose_label")

    stable_centers = [centers_degrees[index].tolist() for index in order]
    return result, {
        "status": "fitted_on_train_reference_geometry",
        "groups": groups,
        "seed": seed,
        "features": feature_names,
        "feature_definitions": [list(triple) for triple in POSE_TRIPLES],
        "train_samples": int(len(train)),
        "train_subjects": int(train.subject_id.nunique()),
        "centers_degrees": stable_centers,
        "assignment": "nearest frozen standardized train centroid",
        "interpretation": "anonymous 2-D static geometry strata; not clinical pose classes",
    }


def development_coverage_lock(
    frames: pd.DataFrame,
    *,
    minimum_images: int = 30,
    minimum_subjects: int = 5,
    minimum_pose_groups: int = 3,
    approved_on_development: bool = False,
    justification: str = "",
) -> dict[str, Any]:
    """Report verified development coverage; counts alone never approve a protocol.

    Anonymous geometry clusters remain exploratory strata, not verified poses.
    The canonical notebook 02 additionally writes the lock before test processing.
    """
    development = frames[frames.split.isin(["train", "validation"])].copy()
    verified = development["reference_verified"].eq(True) if "reference_verified" in development else pd.Series(False, index=development.index)
    development = development.loc[verified]
    labels = development.pose_label.fillna("").astype(str).str.strip().str.lower()
    pose_verified = development["pose_label_verified"].eq(True) if "pose_label_verified" in development else pd.Series(False, index=development.index)
    valid_labels = labels[pose_verified & ~labels.isin({"", "unknown", "unknown_pose", "none", "nan"}) & ~labels.str.startswith("geometry_group")]
    evidence = {
        "development_images": int(len(development.drop_duplicates(["image_id", "sample_frame"]))),
        "development_subjects": int(development.subject_id.nunique()),
        "development_pose_groups": int(valid_labels.nunique()),
    }
    coverage_ready = (
        evidence["development_images"] >= minimum_images
        and evidence["development_subjects"] >= minimum_subjects
        and evidence["development_pose_groups"] >= minimum_pose_groups
    )
    confirmed = bool(coverage_ready and approved_on_development is True and justification.strip())
    return {
        **evidence,
        "coverage_ready": bool(coverage_ready),
        "confirmed_on_development": confirmed,
        "selection_split": "train+validation",
        "requirements": {
            "images": minimum_images,
            "subjects": minimum_subjects,
            "pose_groups": minimum_pose_groups,
        },
        "justification": justification.strip() if confirmed else "Pilot: doğrulanmış kapsam ve açık geliştirme onayı gerekli.",
    }
