"""Reference-only main-study metadata proposals; never a runtime risk input.

No RGB alignment, occlusion or independent geometry approval is fabricated.
The old v1 pilot and the v1_main manual workflow are untouched.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from physioload.reference_projection import FIT3D_JOINTS, MPI_JOINTS, fit_world, mpi_annotations
from physioload.reference import camera_index_from_name
from physioload.prevalidation import KEY, project_candidate
from physioload.validation_calibration import assert_subject_disjoint

AUTO_VERSION = "v2_main_auto"
TARGET = 1000
SEED = 42
REVISION = "reference_torso_and_posture_proposal_v1"
VIEW_LABELS = {"front", "back", "side", "oblique"}
TRIPLES = (("left_hip", "left_knee", "left_ankle"),
           ("right_hip", "right_knee", "right_ankle"),
           ("left_shoulder", "left_elbow", "left_wrist"),
           ("right_shoulder", "right_elbow", "right_wrist"))


def is_auto_version(version):
    return str(version) == AUTO_VERSION or str(version).startswith(AUTO_VERSION + "_")


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(v).all() or length <= 1e-10:
        raise ValueError("degenerate_reference_axis")
    return v / length


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def camera_points(row):
    """The same anatomical mapping and camera XYZ convention as reference_projection."""
    frame = int(row.sample_frame)
    if frame < 0:
        raise ValueError("negative_reference_frame")
    if row.dataset == "Fit3D":
        mapping = FIT3D_JOINTS
        extr = json.loads(Path(row.camera_path).read_text())["extrinsics"]
        rotation = np.asarray(extr["R"], float).reshape(3, 3)
        center = np.asarray(extr["T"], float).reshape(3)
        if (not np.isfinite(rotation).all() or not np.isfinite(center).all()
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=.01)
                or not np.isclose(np.linalg.det(rotation), 1, atol=.01)):
            raise ValueError("invalid_camera_extrinsics")
        xyz = (fit_world(row.reference_path)[frame] - center) @ rotation.T
    elif row.dataset == "MPI-INF-3DHP":
        mapping = MPI_JOINTS
        index = camera_index_from_name(row.camera_id)
        xyz = np.asarray(mpi_annotations(row.reference_path)["annot3"].reshape(-1)[index],
                         float).reshape(-1, 28, 3)[frame]
    else:
        raise ValueError("unsupported_dataset")
    return {name: xyz[i] for name, i in mapping.items()}


def torso_orientation(points, boundary_margin=5.0):
    """Reference camera-to-torso bearing, not a local joint plane or RGB estimate.

    Camera XYZ uses x right, y down, z forward. Anatomical R-L crossed with
    torso-up has a back-facing normal; up crossed with R-L is forward.
    Project the viewing ray perpendicular to torso-up to classify bearing;
    keep the full frontal-plane deviation as a separate reference diagnostic.
    """
    names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    p = np.asarray([points[n] for n in names], float)
    if p.shape != (4, 3) or not np.isfinite(p).all() or (p[:, 2] <= 0).any():
        raise ValueError("invalid_torso_reference")
    up = unit(p[:2].mean(axis=0) - p[2:].mean(axis=0))
    shoulder = unit(p[1] - p[0])
    hip = unit(p[3] - p[2])
    if angle(shoulder, hip) > 30:
        raise ValueError("torso_twist_review_required")
    lateral = unit(shoulder + hip)
    if abs(float(np.dot(lateral, up))) > .95:
        raise ValueError("degenerate_torso_plane")
    lateral = unit(lateral - np.dot(lateral, up) * up)
    forward = unit(np.cross(up, lateral))
    ray = unit(-p.mean(axis=0))
    horizontal = ray - np.dot(ray, up) * up
    if np.linalg.norm(horizontal) < .25:
        raise ValueError("near_overhead_view_review_required")
    yaw = angle(forward, horizontal)
    full = angle(forward, ray)
    frontal = min(full, 180 - full)
    bounds = (22.5, 67.5, 112.5, 157.5)
    label = ("front" if yaw < bounds[0] else "oblique" if yaw < bounds[1]
             else "side" if yaw < bounds[2] else "oblique" if yaw < bounds[3]
             else "back")
    if min(abs(yaw - b) for b in bounds) <= boundary_margin:
        label = "unknown"
    return dict(auto_view=label, reference_torso_bearing_deg=yaw,
                reference_frontal_plane_deviation_deg=frontal,
                reference_view_basis=REVISION + ":camera_xyz;anatomical_shoulders_hips;torso_ray")


def pose_proposal(points):
    """Conservative geometric proposals; seated/squat ambiguity stays unknown."""
    def joint(side, names):
        a, b, c = [np.asarray(points[side + "_" + n], float) for n in names]
        return angle(a-b, c-b)
    up = unit((points["left_shoulder"] + points["right_shoulder"]
               - points["left_hip"] - points["right_hip"]) / 2)
    knees = [joint(s, ("hip", "knee", "ankle")) for s in ("left", "right")]
    hips = [joint(s, ("shoulder", "hip", "knee")) for s in ("left", "right")]
    shoulders = [joint(s, ("hip", "shoulder", "wrist")) for s in ("left", "right")]
    if min(knees) >= 160 and min(hips) >= 150:
        if min(shoulders) >= 130:
            return "arms_raised"
        if max(shoulders) <= 65:
            return "standing"
    if min(knees) >= 155 and max(hips) <= 135:
        return "trunk_flexion"
    # Deep bilateral flexion can be sitting OR squatting; require context.
    return "unknown"


def balanced_pick(rows, target=TARGET, seed=SEED):
    """Deterministic subject-first, pose/view/trial/camera round-robin.

    Split assignment is never modified. Each identity may occur once only.
    Coverage is checked separately; no target is obtained by duplicating rows.
    """
    if target < 1 or rows.duplicated(KEY).any():
        raise ValueError("invalid_target_or_duplicate_identity")
    assert_subject_disjoint(rows)
    if rows.empty:
        return rows.copy()
    pool = rows.sort_values(KEY, kind="stable").copy()
    pool["_order"] = np.random.default_rng(seed).random(len(pool))
    people = []
    for _, subject in pool.groupby(["split", "dataset", "subject_id"], sort=True):
        strata = [deque(g.sort_values("_order").index.tolist())
                  for _, g in subject.groupby(["pose_label", "view_label", "trial_id", "camera_id"],
                                               sort=True, dropna=False)]
        people.append(deque(strata))
    chosen = []
    while people and len(chosen) < min(target, len(pool)):
        remaining = []
        for person in people:
            if len(chosen) >= target:
                break
            group = person.popleft()
            chosen.append(group.popleft())
            if group:
                person.append(group)
            if person:
                remaining.append(person)
        people = remaining
    return pool.loc[chosen].drop(columns="_order").copy()


def proposals(session, frames, maximum_error):
    """Hash-bound proposals for existing evidence queue; no review journal writes."""
    assert_subject_disjoint(frames)
    if frames.duplicated(KEY).any():
        raise ValueError("duplicate_static_identity")
    indexed = frames.copy()
    indexed["key"] = indexed.image_id.astype(str) + "::" + indexed.sample_frame.astype(int).astype(str)
    indexed = indexed.set_index("key", verify_integrity=True)
    records = []
    from physioload.terminal import tqdm
    for key in tqdm(session.rows.key, desc="02b | Otomatik referans etiketleri", unit="kare"):
        rec = dict(key=key, auto_view="unknown", auto_pose="unknown",
                   reference_torso_bearing_deg=np.nan,
                   reference_frontal_plane_deviation_deg=np.nan,
                   reference_view_basis="", auto_reference_ok=False,
                   review_sha256="", auto_reason="")
        try:
            row = indexed.loc[key]
            _, _, _, sha = session.evidence(key)
            rec["review_sha256"] = sha
            # MPI has an independent supplied annot2 consistency check.
            # Fit3D projection and in-frame coordinates alone do NOT prove RGB alignment.
            projected = project_candidate(row, maximum_error)
            observed = {p["landmark"] for p in projected if p["observed"]}
            if not any(set(t) <= observed for t in TRIPLES):
                raise ValueError("no_valid_reference_joint_angle")
            rec["auto_reference_ok"] = True
            xyz = camera_points(row)
            try:
                rec.update(torso_orientation(xyz))
            except (ValueError, KeyError) as exc:
                rec["auto_reason"] = str(exc)
            try:
                rec["auto_pose"] = pose_proposal(xyz)
            except (ValueError, KeyError) as exc:
                rec["auto_reason"] += "; " + str(exc)
        except (ValueError, OSError, IndexError, KeyError, TypeError) as exc:
            rec["auto_reason"] = str(exc)
        records.append(rec)
    out = pd.DataFrame(records)
    out.to_csv(session.directory / "automatic_reference_proposals.csv", index=False)
    # Provisional 1000: metadata/geometry only, not scientific approval.
    pool = indexed.reset_index().merge(out, on="key", validate="one_to_one")
    pool = pool[pool.auto_reference_ok & pool.auto_view.ne("unknown") & pool.auto_pose.ne("unknown")].copy()
    pool["pose_label"], pool["view_label"] = pool.auto_pose, pool.auto_view
    provisional = balanced_pick(pool)
    provisional.to_csv(session.directory / "provisional_1000.csv", index=False)
    return out, provisional


def attach_reference_metadata(selected, session):
    """Reference fields cannot populate view_deviation_deg or runtime B."""
    path = session.directory / "automatic_reference_proposals.csv"
    if not path.is_file():
        raise ValueError("Run the automatic proposal cell before final selection")
    auto = pd.read_csv(path).set_index("key", verify_integrity=True)
    result = selected.copy()
    for i, row in result.iterrows():
        key = f"{row.image_id}::{int(row.sample_frame)}"
        if key not in auto.index:
            continue
        a = auto.loc[key]
        _, _, _, sha = session.evidence(key)
        if a.review_sha256 != sha or not bool(a.auto_reference_ok):
            continue
        # Preserve review disagreements for auditing, never silently relabel.
        result.loc[i, "reference_auto_view"] = a.auto_view
        result.loc[i, "reference_auto_pose"] = a.auto_pose
        result.loc[i, "reference_torso_bearing_deg"] = a.reference_torso_bearing_deg
        result.loc[i, "reference_frontal_plane_deviation_deg"] = a.reference_frontal_plane_deviation_deg
        result.loc[i, "reference_view_basis"] = a.reference_view_basis
        result.loc[i, "reference_view_agrees"] = bool(a.auto_view == row.view_label)
    return result


def automatic_coverage_ok(rows):
    """Additional view diversity gate; existing main_coverage still applies."""
    if len(rows) != TARGET or not VIEW_LABELS <= set(rows.view_label):
        return False
    return True
