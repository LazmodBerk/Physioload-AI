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

AUTO_VERSION = "v2_main_auto_5view"
TARGET = 1000
SEED = 42
REVISION = "reference_torso_and_posture_proposal_v2_five_views"
VIEW_ORDER = ("front", "front_oblique", "side", "back_oblique", "back")
VIEW_LABELS = set(VIEW_ORDER)
VIEW_BOUNDARIES = (22.5, 67.5, 112.5, 157.5)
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


def classify_bearing(degrees):
    """Half-open view bins; 180 belongs to back, exact boundaries go upwards."""
    degrees = float(degrees)
    if not np.isfinite(degrees) or not 0 <= degrees <= 180:
        raise ValueError("invalid_reference_bearing")
    return VIEW_ORDER[int(np.searchsorted(VIEW_BOUNDARIES, degrees, side="right"))]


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
    # Snap numerical roundoff at mathematical boundaries, not real deviations.
    for boundary in VIEW_BOUNDARIES:
        if abs(yaw - boundary) < 1e-9:
            yaw = boundary
            break
    label = classify_bearing(yaw)
    return dict(auto_view=label, reference_torso_bearing_deg=yaw,
                reference_view_boundary_review=min(abs(yaw-b) for b in VIEW_BOUNDARIES) <= boundary_margin,
                reference_frontal_plane_deviation_deg=frontal,
                reference_view_basis=REVISION + ":camera_xyz;anatomical_shoulders_hips;torso_ray")


def pose_proposal(points, trial_id=""):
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
    # Trial metadata is a suggestion only, not a verified semantic label.
    trial = str(trial_id).lower()
    if max(knees) <= 150 and max(hips) <= 155:
        if "squat" in trial and "sit" not in trial:
            return "squat"
        if any(t in trial for t in ("seated", "sitting", "sit_down")):
            return "seated"
    if min(knees) <= 140 and max(knees) >= 155 and "lunge" in trial:
        return "lunge"
    return "unknown"


def balanced_pick(rows, target=TARGET, seed=SEED):
    """Round-robin views, splits, subjects, poses and trials/cameras.

    Target 200 per view for 1000 samples; redistribute real available rows
    when a class is scarce. Keep original indices for inclusion auditing.
    """
    if target < 1 or rows.duplicated(KEY).any() or not rows.index.is_unique:
        raise ValueError("invalid_target_or_duplicate_identity")
    assert_subject_disjoint(rows)
    if rows.empty:
        return rows.copy()
    pool = rows.sort_values(KEY, kind="stable").copy()
    pool["_order"] = np.random.default_rng(seed).random(len(pool))
    views = []
    for view in VIEW_ORDER:
        g = pool[pool.view_label.eq(view)]
        if g.empty:
            continue
        partitions = []
        for _, part in g.groupby("split", sort=True):
            people = []
            for _, subject in part.groupby(["dataset", "subject_id"], sort=True):
                strata = [deque(h.sort_values("_order").index.tolist())
                          for _, h in subject.groupby(["pose_label", "trial_id", "camera_id"],
                                                      sort=True, dropna=False)]
                people.append(deque(strata))
            partitions.append(deque(people))
        views.append(deque(partitions))
    chosen = []
    while views and len(chosen) < target:
        remaining = []
        for view in views:
            if len(chosen) >= target:
                break
            partition = view.popleft()
            person = partition.popleft()
            group = person.popleft()
            chosen.append(group.popleft())
            if group:
                person.append(group)
            if person:
                partition.append(person)
            if partition:
                view.append(partition)
            if view:
                remaining.append(view)
        views = remaining
    return pool.loc[chosen].drop(columns="_order").copy()


def reference_metadata(row):
    """Use real raw reference coordinates, never an uncalibrated image guess."""
    rec = dict(auto_view="unknown", auto_pose="unknown",
               reference_torso_bearing_deg=np.nan,
               reference_frontal_plane_deviation_deg=np.nan,
               reference_view_boundary_review=False, reference_view_basis="",
               auto_reason="")
    try:
        xyz = camera_points(row)
        rec.update(torso_orientation(xyz))
        try:
            rec["auto_pose"] = pose_proposal(xyz, row.trial_id)
        except (ValueError, KeyError, TypeError) as exc:
            rec["auto_reason"] = "pose:" + str(exc)
    except (ValueError, OSError, IndexError, KeyError, TypeError) as exc:
        rec["auto_reason"] = str(exc)
    return rec


def scan_reference_candidates(frames):
    """Scan real readable static candidates before generating evidence overlays."""
    assert_subject_disjoint(frames)
    if frames.duplicated(KEY).any():
        raise ValueError("duplicate_static_identity")
    from physioload.terminal import tqdm
    pool = frames[frames.rgb_readable.eq(True)].sort_values(
        ["reference_path", "camera_path", "sample_frame"], kind="stable")
    records = [{**{k: getattr(r, k) for k in KEY}, **reference_metadata(r)}
               for r in tqdm(pool.itertuples(index=False), total=len(pool),
                             desc="02b | Referans kamera taraması", unit="kare")]
    columns = KEY + ["auto_view", "auto_pose", "reference_torso_bearing_deg",
        "reference_frontal_plane_deviation_deg", "reference_view_boundary_review",
        "reference_view_basis", "auto_reason"]
    return pd.DataFrame(records, columns=columns)


def ranked_evidence_queue(frames, directory, limit):
    """Pre-rank five views and retain existing evidence identities."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    auto = scan_reference_candidates(frames)
    auto.to_csv(directory / "automatic_candidate_scan.csv", index=False)
    pool = frames.merge(auto, on=KEY, validate="one_to_one")
    eligible = pool[pool.auto_view.isin(VIEW_ORDER)].copy()
    eligible["view_label"], eligible["pose_label"] = eligible.auto_view, eligible.auto_pose
    prior_path = directory / "frame_evidence_queue.csv"
    prior = frames.iloc[:0].copy()
    if prior_path.exists():
        keys = pd.read_csv(prior_path)[KEY].drop_duplicates()
        prior = keys.merge(frames, on=KEY, validate="one_to_one")
        if len(prior) != len(keys):
            raise ValueError("Prior queue differs from static scan; choose a new version.")
    remaining = eligible.merge(prior[KEY].assign(_already=True), on=KEY, how="left",
                               validate="one_to_one")
    remaining = remaining[remaining._already.isna()].drop(columns="_already")
    need = max(0, int(limit) - len(prior))
    pick = balanced_pick(remaining, target=need) if need else remaining.iloc[:0]
    additional = pick[KEY].merge(frames, on=KEY, validate="one_to_one")
    result = pd.concat([prior, additional], ignore_index=True)
    if result.duplicated(KEY).any():
        raise ValueError("duplicate_evidence_identity")
    return result


def audit_pilot_views(env):
    """Read the old 150+50 manifests without changing the pilot files."""
    pilot = env.with_version("v1")
    result = []
    for subset, name in (("main", "prevalidation_selection.csv"),
                         ("reserve", "prevalidation_reserve.csv")):
        path = pilot.processed_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = pd.read_csv(path)
        if rows.duplicated(KEY).any():
            raise ValueError("duplicate_pilot_identity")
        for row in rows.itertuples(index=False):
            meta = reference_metadata(row)
            result.append({**{k: getattr(row, k) for k in KEY},
                "subset": subset, "dataset": row.dataset, "subject_id": row.subject_id,
                "camera_id": row.camera_id, "old_view": row.view_label, **meta,
                "reclassification": ("unavailable" if meta["auto_view"] == "unknown"
                    else "same" if meta["auto_view"] == row.view_label else "changed")})
    report = pd.DataFrame(result)
    if report.duplicated(KEY).any():
        raise ValueError("pilot_main_reserve_overlap")
    report.to_csv(env.metrics_dir / "pilot_view_reclassification.csv", index=False)
    return report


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
                   reference_view_boundary_review=False,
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
            rec.update(reference_metadata(row))
        except (ValueError, OSError, IndexError, KeyError, TypeError) as exc:
            rec["auto_reason"] = str(exc)
        records.append(rec)
    out = pd.DataFrame(records)
    out.to_csv(session.directory / "automatic_reference_proposals.csv", index=False)
    # Provisional 1000: metadata/geometry only, not scientific approval.
    pool = indexed.reset_index().merge(out, on="key", validate="one_to_one")
    pool = pool[pool.auto_reference_ok & pool.auto_view.isin(VIEW_ORDER)].copy()
    # Uncertain semantic poses remain reviewable.
    pool["pose_label"], pool["view_label"] = pool.auto_pose, pool.auto_view
    provisional = balanced_pick(pool)
    provisional.to_csv(session.directory / "provisional_1000.csv", index=False)
    return out, provisional


def attach_reference_metadata(selected, session):
    """Use numeric bins; retain manual label and require compatible evidence.

    Old coarse front/back can become adjacent front/back oblique. An opposing
    or incompatible label requires review, not automatic scientific approval.
    """
    path = session.directory / "automatic_reference_proposals.csv"
    if not path.is_file():
        raise ValueError("Run automatic proposal cell first")
    auto = pd.read_csv(path).set_index("key", verify_integrity=True)
    result = selected.copy()
    result["reviewed_view_label"] = result.view_label
    result["reference_auto_view"] = "unknown"
    result["reference_auto_pose"] = "unknown"
    result["reference_torso_bearing_deg"] = np.nan
    result["reference_frontal_plane_deviation_deg"] = np.nan
    result["reference_view_basis"] = ""
    result["reference_view_boundary_review"] = False
    result["reference_view_agrees"] = False
    result["reference_view_usable"] = False
    for i, row in result.iterrows():
        key = f"{row.image_id}::{int(row.sample_frame)}"
        if key not in auto.index:
            continue
        a = auto.loc[key]
        _, _, _, sha = session.evidence(key)
        if (a.review_sha256 != sha or str(a.auto_reference_ok).lower() != "true"
                or a.auto_view not in VIEW_LABELS or not np.isfinite(a.reference_torso_bearing_deg)
                or a.reference_view_basis != REVISION + ":camera_xyz;anatomical_shoulders_hips;torso_ray"
                or classify_bearing(a.reference_torso_bearing_deg) != a.auto_view):
            continue
        result.loc[i, "reference_auto_view"] = a.auto_view
        result.loc[i, "reference_auto_pose"] = a.auto_pose
        result.loc[i, "reference_torso_bearing_deg"] = a.reference_torso_bearing_deg
        result.loc[i, "reference_frontal_plane_deviation_deg"] = a.reference_frontal_plane_deviation_deg
        result.loc[i, "reference_view_basis"] = a.reference_view_basis
        result.loc[i, "reference_view_boundary_review"] = str(a.reference_view_boundary_review).lower() == "true"
        result.loc[i, "reference_view_agrees"] = bool(a.auto_view == row.view_label)
        compatible = (a.auto_view == row.view_label
            or (row.view_label == "front" and a.auto_view == "front_oblique")
            or (row.view_label == "back" and a.auto_view == "back_oblique")
            or (row.view_label == "oblique" and a.auto_view in {"front_oblique", "back_oblique"}))
        if not compatible:
            continue
        result.loc[i, "reference_view_usable"] = True
        result.loc[i, "view_label"] = a.auto_view
        if a.auto_view != row.view_label:
            result.loc[i, "bilateral_comparable"] = False
            result.loc[i, "bilateral_review_status"] = "unknown"
            result.loc[i, "bilateral_review_evidence"] = "View reclassified; independent bilateral review required."
    return result


def view_coverage(rows):
    records = []
    for scope, group in [("all", rows), *[(s, rows[rows.split.eq(s)])
                                         for s in ("train", "validation", "test")]]:
        for view in VIEW_ORDER:
            g = group[group.view_label.eq(view)]
            records.append(dict(scope=scope, view_label=view, images=len(g),
                subjects=g.subject_id.nunique(),
                planning_target=TARGET//len(VIEW_ORDER) if scope == "all" else np.nan,
                planning_shortfall=max(0, TARGET//len(VIEW_ORDER)-len(g)) if scope == "all" else np.nan))
    return pd.DataFrame(records)


def automatic_coverage_ok(rows):
    if len(rows) != TARGET or not VIEW_LABELS <= set(rows.view_label):
        return False
    return "reference_view_usable" in rows and bool(rows.reference_view_usable.eq(True).all())
