"""Automatic engineering-pilot view labels with explicit provenance.

The 0–180 degree bearing comes from calibrated dataset 3D/camera geometry.
MediaPipe is used only as an RGB/reference consistency diagnostic.  Therefore
the result is not presented as independent human ground truth or a clinical
camera-angle measurement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from physioload.auto_main_selection import (
    VIEW_BOUNDARIES, VIEW_ORDER, balanced_pick, reference_metadata,
)
from physioload.landmarks import COMMON_LANDMARKS, map_to_common
from physioload.pose import MediaPipePoseEstimator
from physioload.prevalidation import KEY, project_candidate
from physioload.runtime_cache import ResumableCsvBatches
from physioload.validation_calibration import assert_subject_disjoint


METHOD = "calibrated_3d_bearing_plus_mediapipe_rgb_consistency_v1"
CRITICAL = {
    "left_shoulder", "right_shoulder", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
}
VIEW_CENTRES = dict(zip(VIEW_ORDER, (0.0, 45.0, 90.0, 135.0, 180.0)))


@dataclass(frozen=True)
class AutomaticLabelConfig:
    minimum_common_landmarks: int = 8
    minimum_mean_confidence: float = 0.50
    maximum_normalized_rmse: float = 0.08
    boundary_exclusion_deg: float = 5.0
    seed: int = 42


def view_bin_deviation(degrees: float, label: str) -> float:
    if label not in VIEW_CENTRES or not np.isfinite(degrees):
        raise ValueError("invalid_view_label_or_angle")
    return float(abs(float(degrees) - VIEW_CENTRES[label]))


def alignment_metrics(prediction_xy, confidence, reference_xy, reference_observed, width, height,
                      config: AutomaticLabelConfig = AutomaticLabelConfig()):
    prediction_xy = np.asarray(prediction_xy, float)
    confidence = np.asarray(confidence, float)
    reference_xy = np.asarray(reference_xy, float)
    reference_observed = np.asarray(reference_observed, bool)
    critical = np.asarray([name in CRITICAL for name in COMMON_LANDMARKS])
    valid = (critical & reference_observed & np.isfinite(reference_xy).all(axis=1)
             & np.isfinite(prediction_xy).all(axis=1) & np.isfinite(confidence))
    count = int(valid.sum())
    if count:
        errors = np.linalg.norm(prediction_xy[valid] - reference_xy[valid], axis=1)
        rmse = float(np.sqrt(np.mean(errors ** 2)) / np.hypot(float(width), float(height)))
        mean_confidence = float(np.mean(confidence[valid]))
    else:
        rmse, mean_confidence = np.nan, np.nan
    passed = bool(
        count >= config.minimum_common_landmarks
        and np.isfinite(rmse) and rmse <= config.maximum_normalized_rmse
        and np.isfinite(mean_confidence) and mean_confidence >= config.minimum_mean_confidence
    )
    return {
        "automatic_common_landmarks": count,
        "automatic_alignment_rmse_norm": rmse,
        "automatic_pose_confidence": mean_confidence,
        "automatic_rgb_reference_consistent": passed,
    }


def _read_rgb(row):
    if row.source_kind == "video":
        capture = cv2.VideoCapture(str(row.image_path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(row.sample_frame))
            ok, bgr = capture.read()
            ok = ok and int(capture.get(cv2.CAP_PROP_POS_FRAMES)) == int(row.sample_frame) + 1
        finally:
            capture.release()
        if not ok:
            raise ValueError("rgb_frame_read_failed")
    else:
        bgr = cv2.imread(str(row.image_path))
    if bgr is None or bgr.shape[:2] != (int(row.height), int(row.width)):
        raise ValueError("rgb_resolution_mismatch")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _reference_arrays(row):
    points = project_candidate(row)
    table = pd.DataFrame(points).set_index("landmark").reindex(COMMON_LANDMARKS)
    return table[["x", "y"]].to_numpy(float), table.observed.fillna(False).to_numpy(bool)


def label_one(row, estimator, config: AutomaticLabelConfig = AutomaticLabelConfig()):
    identity = {name: getattr(row, name) for name in KEY}
    record = {
        **identity, "automatic_label_method": METHOD, "automatic_label_status": "failed",
        "view_orientation_deg": np.nan, "view_label": "unknown",
        "view_bin_deviation_deg": np.nan, "pose_label": "unknown",
        "automatic_boundary_ambiguous": True, "automatic_failure_reason": "",
    }
    try:
        metadata = reference_metadata(row)
        label = metadata["auto_view"]
        bearing = float(metadata["reference_torso_bearing_deg"])
        if label not in VIEW_ORDER or metadata["auto_pose"] == "unknown":
            raise ValueError(metadata.get("auto_reason") or "reference_label_unavailable")
        rgb = _read_rgb(row)
        result = estimator.predict(rgb)
        common = map_to_common(result.keypoints_xy, result.confidence, backend="mediapipe")
        reference_xy, reference_observed = _reference_arrays(row)
        metrics = alignment_metrics(common.xy, common.confidence, reference_xy,
                                    reference_observed, row.width, row.height, config)
        boundary_distance = min(abs(bearing - edge) for edge in VIEW_BOUNDARIES)
        ambiguous = bool(boundary_distance <= config.boundary_exclusion_deg)
        qualified = bool(metrics["automatic_rgb_reference_consistent"] and not ambiguous)
        record.update(
            view_orientation_deg=bearing,
            view_label=label,
            view_bin_deviation_deg=view_bin_deviation(bearing, label),
            pose_label=metadata["auto_pose"],
            reference_frontal_plane_deviation_deg=metadata["reference_frontal_plane_deviation_deg"],
            automatic_boundary_ambiguous=ambiguous,
            automatic_label_status="qualified" if qualified else "quality_rejected",
            automatic_failure_reason=("" if qualified else
                "view_boundary_ambiguous" if ambiguous else "mediapipe_reference_inconsistent"),
            **metrics,
        )
    except (RuntimeError, ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as error:
        record["automatic_failure_reason"] = str(error)
    return record


def _candidate_queue(frames, limit, seed):
    metadata = pd.DataFrame([
        {**{key: getattr(row, key) for key in KEY}, **reference_metadata(row)}
        for row in frames.itertuples(index=False)
    ])
    pool = frames.merge(metadata, on=KEY, validate="one_to_one")
    pool = pool[pool.auto_view.isin(VIEW_ORDER) & pool.auto_pose.ne("unknown")].copy()
    pool["view_label"], pool["pose_label"] = pool.auto_view, pool.auto_pose
    return balanced_pick(pool, target=min(int(limit), len(pool)), seed=seed)


def scan_automatic_labels(frames, checkpoint_dir, *, estimator=None, limit=600,
                          config: AutomaticLabelConfig = AutomaticLabelConfig()):
    """Run a balanced, resumable RGB/reference scan and retain all failures."""
    assert_subject_disjoint(frames)
    if frames.duplicated(KEY).any():
        raise ValueError("duplicate_static_identity")
    queue = _candidate_queue(frames, limit, config.seed)
    # Keep the checkpoint namespace stable when only ``limit`` grows.  The
    # deterministic balanced queue is prefix-stable, so already processed
    # frames are reused while the source inventory/configuration stays equal.
    source_payload = frames[KEY + ["image_path", "reference_path", "camera_path"]].astype(str)
    signature = {
        "method": METHOD, "config": asdict(config),
        "candidate_source_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(source_payload, index=False).values.tobytes()).hexdigest(),
        "mediapipe_version": version("mediapipe"),
        "model_url": MediaPipePoseEstimator.MODEL_URL,
    }
    store = ResumableCsvBatches(Path(checkpoint_dir), signature=signature)
    model = estimator or MediaPipePoseEstimator()
    completed = store.completed_jobs
    pending = []
    from physioload.terminal import tqdm
    for row in tqdm(queue.itertuples(index=False), total=len(queue),
                    desc="02a | Otomatik RGB-yönelim", unit="kare"):
        job = f"{row.image_id}::{int(row.sample_frame)}"
        if job in completed:
            continue
        pending.append((job, label_one(row, model, config)))
        if len(pending) >= 10:
            store.append([record for _, record in pending], [job for job, _ in pending])
            pending = []
    if pending:
        store.append([record for _, record in pending], [job for job, _ in pending])
    labels = store.load()
    return queue[KEY].merge(labels, on=KEY, validate="one_to_one").merge(
        frames, on=KEY, validate="one_to_one")


def prepare_automatic_prevalidation(env, *, target=150, reserve=50, limit=600,
                                    estimator=None,
                                    config: AutomaticLabelConfig = AutomaticLabelConfig()):
    """Create the v1 engineering selection without manual labels.

    Selection is explicitly marked automatic and is suitable for engineering
    prototyping.  Because MediaPipe participates in RGB consistency checking,
    it must not be described as an independent final model benchmark sample.
    """
    frames = pd.read_csv(env.interim_dir / "static_frames.csv")
    development = frames[frames.split.isin(["train", "validation"])].copy()
    scanned = scan_automatic_labels(
        development, env.checkpoints_dir / "automatic_view_labeling", estimator=estimator,
        limit=limit, config=config,
    )
    scanned.to_csv(env.metrics_dir / "automatic_view_labels.csv", index=False)
    qualified = scanned[scanned.automatic_label_status.eq("qualified")].copy()
    qualified["reference_verified"] = True
    qualified["view_verified"] = True
    qualified["pose_label_verified"] = True
    qualified["rgb_alignment_verified"] = True
    qualified["fit3d_overlay_verified"] = qualified.dataset.eq("Fit3D")
    qualified["plane_valid"] = False
    qualified["bilateral_comparable"] = False
    qualified["bilateral_review_status"] = "automatic_not_independently_reviewed"
    qualified["bilateral_review_evidence"] = ""
    qualified["view_deviation_deg"] = np.nan
    qualified["view_deviation_source"] = "unavailable"
    qualified["view_deviation_basis"] = ""
    qualified["reference_verification_level"] = "automatic_engineering_qc_not_independent_ground_truth"
    qualified["alignment_evidence"] = qualified.apply(
        lambda row: f"{METHOD};rmse_norm={row.automatic_alignment_rmse_norm:.6f};confidence={row.automatic_pose_confidence:.6f}", axis=1)
    qualified["fit3d_overlay_evidence"] = qualified.alignment_evidence
    qualified["view_evidence"] = qualified.apply(
        lambda row: f"{METHOD};bearing_deg={row.view_orientation_deg:.6f};bin_deviation_deg={row.view_bin_deviation_deg:.6f}", axis=1)
    qualified["pose_label_evidence"] = METHOD + ";calibrated_3d_posture_rule"
    qualified["pose_label_source"] = "automatic_calibrated_3d_rule"
    chosen = balanced_pick(qualified, target=min(target + reserve, len(qualified)), seed=config.seed)
    primary, extra = chosen.iloc[:target].copy(), chosen.iloc[target:target + reserve].copy()
    references = []
    indexed = frames.set_index(KEY, verify_integrity=True)
    for row in chosen.itertuples(index=False):
        references.extend(project_candidate(indexed.loc[(row.image_id, row.sample_frame)]))
    reference_columns = KEY + ["landmark", "x", "y", "observed"]
    reference_table = pd.DataFrame(references, columns=reference_columns)
    primary.to_csv(env.processed_dir / "prevalidation_selection.csv", index=False)
    extra.to_csv(env.processed_dir / "prevalidation_reserve.csv", index=False)
    reference_table.merge(primary[KEY], on=KEY, validate="many_to_one").to_csv(
        env.processed_dir / "prevalidation_reference_landmarks.csv", index=False)
    reference_table.merge(extra[KEY], on=KEY, validate="many_to_one").to_csv(
        env.processed_dir / "prevalidation_reserve_reference_landmarks.csv", index=False)
    coverage = pd.DataFrame([{
        "phase": "engineering_prevalidation_automatic", "images": len(primary),
        "subjects": primary.subject_id.nunique(), "verified_poses": primary.pose_label.nunique(),
        "verified_views": primary.view_label.nunique(), "datasets": ",".join(sorted(primary.dataset.unique())),
        "reserve_images": len(extra), "automatic_method": METHOD,
        "independent_ground_truth": False,
        "target_met": bool(len(primary) == target and primary.subject_id.nunique() >= 5
            and primary.pose_label.nunique() >= 3 and primary.view_label.nunique() >= 2
            and set(primary.dataset) == {"Fit3D", "MPI-INF-3DHP"} and len(extra) == reserve),
    }])
    coverage.to_csv(env.metrics_dir / "prevalidation_coverage.csv", index=False)
    return primary, extra, coverage, scanned
