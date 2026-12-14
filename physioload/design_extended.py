"""Extended engineering pilot: reference metadata for sampling only."""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from physioload.reference_projection import FIT3D_JOINTS, MPI_JOINTS, fit_world, mpi_annotations
from physioload.reference import camera_index_from_name

VERSION = "v1_design_extended"
KEY = ["image_id", "sample_frame"]
MODELS = ("mediapipe", "rtmpose", "vitpose_b", "hrnet_w32")
VIEW_ORDER = ("front", "front_oblique", "side", "back_oblique", "back")
VIEW_LABELS = set(VIEW_ORDER)
VIEW_BOUNDARIES = (22.5, 67.5, 112.5, 157.5)
REVISION = "design_reference_torso_v1"
POSE_GOALS = {"standing": 40, "arms_raised": 40, "seated": 35, "squat": 35}

def is_extended(version):
    return str(version) == VERSION or str(version).startswith(VERSION + "_")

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



def proposal(row):
    result = {"auto_view": "unknown", "auto_pose": "unknown",
              "reference_torso_bearing_deg": np.nan, "reference_view_boundary_review": False,
              "auto_reason": ""}
    try:
        xyz = camera_points(row)
        result.update(torso_orientation(xyz))
        try:
            result["auto_pose"] = pose_proposal(xyz, row.trial_id)
        except (ValueError, KeyError, TypeError) as exc:
            result["auto_reason"] = "pose: " + str(exc)
    except (ValueError, OSError, IndexError, KeyError, TypeError) as exc:
        result["auto_reason"] = str(exc)
    return result


def balanced_pick(rows, target=150, seed=42):
    """Fixed metadata-only selection; prioritize pose/view quotas, then diversity.

    Real shortfalls are redistributed; no duplication and no inference error input.
    """
    if target < 1 or rows.duplicated(KEY).any():
        raise ValueError("invalid target or duplicate frame")
    if not rows.split.isin(["train", "validation"]).all():
        raise ValueError("design pilot cannot contain test")
    if rows.groupby("subject_id").split.nunique().gt(1).any():
        raise ValueError("subject leakage")
    p = rows.sort_values(KEY, kind="stable").reset_index(drop=True).copy()
    if p.empty:
        return p
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(p))
    pose = p.pose_label.astype(str).to_numpy()
    view = p.view_label.astype(str).to_numpy()
    dataset = p.dataset.astype(str).to_numpy()
    subject = p.subject_id.astype(str).to_numpy()
    split = p.split.astype(str).to_numpy()
    trial = (p.dataset.astype(str) + "::" + p.subject_id.astype(str) + "::" +
             p.trial_id.astype(str) + "::" + p.camera_id.astype(str)).to_numpy()
    # Relative quota deficit; rare categories have priority but available
    # samples never get duplicated. Dataset/subject/trial terms are tie-breakers.
    goals = {k: v * target / 150 for k,v in POSE_GOALS.items()}
    view_goal = target / 5
    pc, vc, dc, sc, tc, sp = (Counter() for _ in range(6))
    picked = []
    remaining = set(range(len(p)))
    for _ in range(min(target, len(p))):
        def score(i):
            g = goals.get(pose[i], 0)
            pd = max(0., (g-pc[pose[i]])/g) if g else 0.
            vd = max(0., (view_goal-vc[view[i]])/view_goal) if view[i] in VIEW_LABELS else 0.
            return (4*pd + 3*vd + .5/(1+sc[subject[i]]) +
                    .3/(1+dc[dataset[i]]) + .2/(1+tc[trial[i]]) +
                    .4/(1+sp[split[i]]), -int(order[i]))
        i = max(remaining, key=score)
        remaining.remove(i)
        picked.append(i)
        for count, label in ((pc,pose[i]),(vc,view[i]),(dc,dataset[i]),
                             (sc,subject[i]),(tc,trial[i]),(sp,split[i])):
            count[label] += 1
    return p.iloc[picked].reset_index(drop=True)


def coverage_table(rows, target):
    records = []
    for field, goals in (("pose_label", {k: round(v*target/150) for k,v in POSE_GOALS.items()}),
                         ("view_label", {k: round(target/5) for k in VIEW_ORDER})):
        counts = rows[field].value_counts()
        for k in sorted(set(goals) | set(counts.index)):
            actual = int(counts.get(k, 0))
            goal = int(goals.get(k, 0))
            records.append(dict(dimension=field, label=k, target=goal, actual=actual,
                                shortfall=max(0, goal-actual)))
    return pd.DataFrame(records)


def ranked_queue(frames, destination, limit):
    """Propose geometry before creating expensive image overlays.

    Uncertain poses are not dropped; human evidence remains authoritative.
    """
    from physioload.terminal import tqdm
    import hashlib
    pool = frames[frames.split.isin(["train","validation"]) & frames.rgb_readable.eq(True)].copy()
    if pool.duplicated(KEY).any():
        raise ValueError("duplicate frame")
    destination = Path(destination)
    path = destination / "design_reference_proposals.csv"
    sigpath = destination / "design_reference_proposals.sha256"
    digest = hashlib.sha256((REVISION + pool.to_csv(index=False)).encode()).hexdigest()
    if path.is_file() and sigpath.is_file() and sigpath.read_text() == digest:
        scan = pd.read_csv(path)
    else:
        records = [{**{k:getattr(r,k) for k in KEY}, **proposal(r)}
                   for r in tqdm(pool.itertuples(index=False), total=len(pool),
                                 desc="Tasarım | Referans önerileri", unit="kare")]
        scan = pd.DataFrame(records, columns=KEY+["auto_view","auto_pose","reference_torso_bearing_deg",
                    "reference_view_boundary_review","auto_reason","reference_frontal_plane_deviation_deg","reference_view_basis"])
        scan.to_csv(path,index=False)
        sigpath.write_text(digest)
    candidates = pool.merge(scan,on=KEY,validate="one_to_one")
    candidates["pose_label"] = candidates.auto_pose
    candidates["view_label"] = candidates.auto_view
    # Pose/view unknown is a review candidate, never an automatic approval.
    queue_path = destination / "frame_evidence_queue.csv"
    prior = pool.iloc[:0]
    if queue_path.is_file():
        keys = pd.read_csv(queue_path)[KEY].drop_duplicates()
        prior = keys.merge(pool,on=KEY,validate="one_to_one")
        if len(prior)!=len(keys):
            raise ValueError("Existing review keys absent from scan; use a new version")
    left = candidates.merge(prior[KEY].assign(_prior=True),on=KEY,how="left")
    left = left[left._prior.isna()].drop(columns="_prior")
    need=max(0,int(limit)-len(prior))
    chosen=balanced_pick(left,target=need) if need else left.iloc[:0]
    return pd.concat([prior,chosen[KEY].merge(pool,on=KEY,validate="one_to_one")],ignore_index=True)


def review_suggestions(session):
    table=pd.read_csv(session.directory/"design_reference_proposals.csv")
    table["key"]=table.image_id.astype(str)+"::"+table.sample_frame.astype(int).astype(str)
    return table


def reference_selection_metadata(suggestion):
    """Reference-only camera bearing for sample selection, never a B-risk input."""
    if not suggestion:
        return {}
    try:
        bearing = float(suggestion.get("reference_torso_bearing_deg"))
        label = classify_bearing(bearing)
    except (TypeError, ValueError):
        return {}
    basis = suggestion.get("reference_view_basis")
    if (label != suggestion.get("auto_view")
            or basis != REVISION + ":camera_xyz;anatomical_shoulders_hips;torso_ray"):
        return {}
    return {
        "reference_torso_bearing_deg": bearing,
        "reference_view_label": label,
        "reference_view_basis": basis,
        "reference_view_boundary_review": min(abs(bearing-b) for b in VIEW_BOUNDARIES) <= 5.0,
        "reference_view_source": "calibrated_3d_reference_selection_only",
    }


def selection_reference_audit(selected, reserve, directory):
    """Keep reference orientation in a separate audit, outside measurement/risk tables."""
    proposals = pd.read_csv(Path(directory) / "design_reference_proposals.csv")
    records = []
    for scope, table in (("main", selected), ("reserve", reserve)):
        joined = table[KEY + ["dataset", "view_label", "pose_label"]].merge(
            proposals, on=KEY, how="left", validate="one_to_one")
        for row in joined.to_dict("records"):
            meta = reference_selection_metadata(row)
            records.append({**{k: row[k] for k in KEY + ["dataset", "view_label", "pose_label"]},
                            "scope": scope, **meta,
                            "reference_view_matches_manual": (meta["reference_view_label"] == row["view_label"]
                                                               if meta else None)})
    columns = KEY + ["dataset", "view_label", "pose_label", "scope",
                     "reference_torso_bearing_deg", "reference_view_label", "reference_view_basis",
                     "reference_view_boundary_review", "reference_view_source", "reference_view_matches_manual"]
    return pd.DataFrame(records, columns=columns)


def assert_four_model_grid(predictions, frames, names):
    expected = set(MODELS)
    if set(predictions.backend) != expected or predictions.duplicated(KEY+["backend","landmark"]).any():
        raise ValueError("missing/duplicate four-model predictions")
    if len(predictions) != len(frames)*len(expected)*len(names):
        raise ValueError("incomplete four-model prediction grid")
    if set(predictions.landmark) != set(names):
        raise ValueError("unexpected landmark schema")
    if not predictions[KEY].drop_duplicates().merge(frames[KEY],on=KEY,how="outer",indicator=True)._merge.eq("both").all():
        raise ValueError("prediction frame mismatch")
    for _, g in predictions.groupby(KEY+["backend"]):
        if set(g.landmark) != set(names):
            raise ValueError("incomplete per-frame landmark schema")
