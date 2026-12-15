"""Extended engineering pilot: reference metadata for sampling only."""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from physioload.reference_projection import FIT3D_JOINTS, MPI_JOINTS, fit_world, mpi_annotations
from physioload.reference import camera_index_from_name, load_mpi_camera_calibration
from functools import lru_cache

VERSION = "v1_design_extended"
KEY = ["image_id", "sample_frame"]
MODELS = ("mediapipe", "rtmpose", "vitpose_b", "hrnet_w32")
VIEW_ORDER = ("front", "front_oblique", "side", "back_oblique", "back")
VIEW_LABELS = set(VIEW_ORDER)
VIEW_BOUNDARIES = (22.5, 67.5, 112.5, 157.5)
REVISION = "design_reference_ground_heading_v2"
VIEW_BASIS = REVISION + ":camera_xyz;fixed_reference_up;horizontal_hips_shoulders;horizontal_camera_ray"
POSE_REVISION = "pose_support_ambiguity_v3"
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


@lru_cache(maxsize=256)
def camera_rotation(dataset, path, camera_id):
    """World-to-camera rotation, matching the reference projection convention."""
    if dataset == "Fit3D":
        r = np.asarray(json.loads(Path(path).read_text())["extrinsics"]["R"],float).reshape(3,3)
    elif dataset == "MPI-INF-3DHP":
        r = np.asarray(load_mpi_camera_calibration(path,camera_index=camera_index_from_name(camera_id)).rotation,float)
    else:
        raise ValueError("unsupported_dataset")
    if (r.shape != (3,3) or not np.isfinite(r).all()
            or not np.allclose(r @ r.T,np.eye(3),atol=.01)
            or not np.isclose(np.linalg.det(r),1,atol=.01)):
        raise ValueError("invalid_camera_rotation")
    return r


def neutral_up(points):
    """A conservative upright-reference candidate, NOT an arbitrary bent torso."""
    def mid(n):
        return (np.asarray(points["left_"+n],float)+np.asarray(points["right_"+n],float))/2
    torso = unit(mid("shoulder")-mid("hip"))
    legs = unit(mid("hip")-mid("ankle"))
    if angle(torso,legs)>15:
        raise ValueError("not_upright")
    for s in ("left","right"):
        hip,knee,ankle = (np.asarray(points[s+"_"+n],float) for n in ("hip","knee","ankle"))
        if angle(hip-knee,ankle-knee)<165:
            raise ValueError("not_straight_leg")
    candidate = unit(torso+legs)
    # Reject floor poses and cameras that cannot supply an upright seed.
    if np.dot(candidate,np.array([0.,-1.,0.])) < .70:
        raise ValueError("not_upright_in_camera")
    return candidate


def consensus_up(vectors, subjects):
    """Robust world-vertical estimate, with explicit support and agreement."""
    vectors = np.asarray(vectors,float).reshape(-1,3)
    if len(vectors)<8 or len(set(subjects))<2:
        raise ValueError("insufficient_upright_calibration")
    vectors = np.asarray([unit(v) for v in vectors])
    support = vectors @ vectors.T >= np.cos(np.deg2rad(15.))
    best = int(np.argmax(support.sum(axis=1)))
    mask = support[best]
    if mask.sum()<8 or mask.mean()<.75 or len(set(np.asarray(subjects)[mask]))<2:
        raise ValueError("inconsistent_world_vertical")
    up = unit(np.median(vectors[mask],axis=0))
    residual = np.degrees(np.arccos(np.clip(vectors @ up,-1,1)))
    inliers = residual<=15.
    if inliers.mean()<.75 or inliers.sum()<8 or len(set(np.asarray(subjects)[inliers]))<2:
        raise ValueError("inconsistent_world_vertical")
    return up, dict(support=int(inliers.sum()), samples=len(vectors),
                    subjects=len(set(np.asarray(subjects)[inliers])),
                    median_residual_deg=float(np.median(residual[inliers])))


def estimate_world_up(pool):
    """Use only train reference geometry, never benchmark model predictions.
    
    Sample across camera/trial groups, independent of the eventual pilot selection.
    The data-derived vertical is a reference proxy, not a measured gravity vector.
    """
    result = {}
    train = pool[pool.split.eq("train")].sort_values(["dataset","reference_path","camera_id","sample_frame"])
    for dataset, subset in train.groupby("dataset"):
        groups = list(subset.groupby(["subject_id","reference_path","camera_id"],sort=True))
        # Fixed, evenly spaced groups and frames; cap calibration cost.
        if len(groups)>96:
            groups = [groups[i] for i in np.linspace(0,len(groups)-1,96,dtype=int)]
        vectors,subjects = [],[]
        for (subject,_,_),group in groups:
            take = group.iloc[np.unique(np.linspace(0,len(group)-1,min(6,len(group)),dtype=int))]
            for row in take.itertuples(index=False):
                try:
                    points = camera_points(row)
                    up_camera = neutral_up(points)
                    r = camera_rotation(row.dataset,str(row.camera_path),str(row.camera_id))
                    vectors.append(unit(r.T @ up_camera))
                    subjects.append(str(subject))
                except (ValueError, OSError, KeyError, IndexError, TypeError):
                    continue
        try:
            up, diagnostics = consensus_up(vectors,subjects)
            result[dataset] = dict(status="ok",world_up=up.tolist(),**diagnostics)
        except ValueError as exc:
            result[dataset] = dict(status="unavailable",reason=str(exc),samples=len(vectors))
    return result


def torso_orientation(points, ground_up=None, boundary_margin=5.0):
    """Ground-horizontal body heading, independent of torso pitch.
    
    Anatomical right-minus-left fixes the sign. Camera XYZ is right/down/forward.
    Pelvis and shoulders supply horizontal lateral directions; disagreement,
    near-vertical laterals and overhead views require review.
    """
    if ground_up is None:
        raise ValueError("fixed_vertical_required")
    up = unit(ground_up)
    names = ("left_shoulder","right_shoulder","left_hip","right_hip")
    p = np.asarray([points[n] for n in names],float)
    if p.shape != (4,3) or not np.isfinite(p).all() or (p[:,2]<=0).any():
        raise ValueError("invalid_torso_reference")
    def horizontal(v):
        v = unit(v)
        flat = v-np.dot(v,up)*up
        if np.linalg.norm(flat)<.35:
            raise ValueError("degenerate_horizontal_axis")
        return unit(flat)
    shoulders = horizontal(p[1]-p[0])
    hips = horizontal(p[3]-p[2])
    disagreement = angle(shoulders,hips)
    if disagreement>30:
        raise ValueError("torso_twist_review_required")
    # Pelvis dominates, shoulders corroborate; neither tilted torso-up nor
    # head direction changes the reference horizontal plane.
    lateral = unit(2*hips+shoulders)
    forward = unit(np.cross(up,lateral))
    ray = unit(-p[2:].mean(axis=0))
    flat_ray = ray-np.dot(ray,up)*up
    if np.linalg.norm(flat_ray)<.25:
        raise ValueError("near_overhead_view_review_required")
    yaw = angle(forward,flat_ray)
    full = angle(forward,ray)
    for boundary in VIEW_BOUNDARIES:
        if abs(yaw-boundary)<1e-9:
            yaw=boundary
            break
    tilt=angle(p[:2].mean(axis=0)-p[2:].mean(axis=0),up)
    return dict(auto_view=classify_bearing(yaw),reference_torso_bearing_deg=yaw,
                reference_view_boundary_review=min(abs(yaw-b) for b in VIEW_BOUNDARIES)<=boundary_margin,
                reference_frontal_plane_deviation_deg=min(full,180-full),
                reference_view_basis=VIEW_BASIS,reference_torso_tilt_deg=tilt,
                reference_heading_disagreement_deg=disagreement)


def pose_proposal(points, trial_id="", ground_up=None):
    """Geometric proposals, not proof of seat or foot contact."""
    def joint(side, names):
        a, b, c = [np.asarray(points[side + "_" + n], float) for n in names]
        return angle(a-b, c-b)
    sides = ("left", "right")
    up = unit((points["left_shoulder"] + points["right_shoulder"]
               - points["left_hip"] - points["right_hip"]) / 2)
    knees = [joint(s, ("hip", "knee", "ankle")) for s in sides]
    hips = [joint(s, ("shoulder", "hip", "knee")) for s in sides]
    shoulders = [joint(s, ("hip", "shoulder", "wrist")) for s in sides]
    tilt = angle(up, ground_up) if ground_up is not None else None
    trial = str(trial_id).lower().replace("-", "_").replace(" ", "_")
    seated_hint = any(t in trial for t in ("seated", "sitting", "sit_down", "sit_to_stand"))
    # Explicit activity metadata plus flexed hips is a proposal only.
    # Do not label the upright phase of sit-to-stand as seated.
    if seated_hint and max(hips) <= 155 and (max(knees) <= 150 or
            (tilt is not None and tilt >= 40)):
        return "seated"
    if min(knees) >= 160 and min(hips) >= 150 and (tilt is None or tilt <= 25):
        if min(shoulders) >= 130:
            return "arms_raised"
        if max(shoulders) <= 65:
            return "standing"
    # A seated person can also lean forward with nearly straight knees.
    # Only propose an unsupported standing hinge if both thighs and shanks
    # point substantially downwards in the calibrated vertical direction.
    if tilt is not None and min(knees) >= 150 and max(hips) <= 145:
        vertical = unit(ground_up)
        downwards = []
        for s in sides:
            hip, knee, ankle = [np.asarray(points[s+"_"+n], float)
                                for n in ("hip", "knee", "ankle")]
            downwards.extend((float(np.dot(unit(hip-knee), vertical)),
                              float(np.dot(unit(knee-ankle), vertical))))
        if tilt >= 40 and min(downwards) >= .65 and not seated_hint:
            return "trunk_flexion"
        # Extended seated legs and unsupported hinge ambiguity need RGB review.
        return "unknown"
    if max(knees) <= 150 and max(hips) <= 155:
        if "squat" in trial and not seated_hint:
            return "squat"
        if seated_hint:
            return "seated"
    if min(knees) <= 140 and max(knees) >= 155 and "lunge" in trial:
        return "lunge"
    return "unknown"


def proposal(row, calibration=None):
    result = {"auto_view": "unknown", "auto_pose": "unknown",
              "reference_torso_bearing_deg": np.nan, "reference_view_boundary_review": False,
              "auto_reason": ""}
    try:
        xyz = camera_points(row)
        info = (calibration or {}).get(row.dataset,{})
        if info.get("status")!="ok":
            raise ValueError("fixed_vertical_unavailable")
        r = camera_rotation(row.dataset,str(row.camera_path),str(row.camera_id))
        ground_up = unit(r @ np.asarray(info["world_up"],float))
        # Upright reference frames provide a per-frame convention sanity check.
        try:
            observed_up = neutral_up(xyz)
        except ValueError:
            observed_up = None
        if observed_up is not None and angle(ground_up,observed_up)>25:
            raise ValueError("camera_vertical_inconsistent_with_upright_reference")
        result.update(torso_orientation(xyz,ground_up))
        try:
            result["auto_pose"] = pose_proposal(xyz,row.trial_id,ground_up)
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
    digest = hashlib.sha256((REVISION + POSE_REVISION + pool.to_csv(index=False)).encode()).hexdigest()
    if path.is_file() and sigpath.is_file() and sigpath.read_text() == digest:
        scan = pd.read_csv(path)
    else:
        from physioload.reference_review import atomic_json
        calibration = estimate_world_up(pool)
        atomic_json(destination/"design_reference_vertical_calibration.json",
                    {"revision":REVISION,"datasets":calibration})
        records = [{**{k:getattr(r,k) for k in KEY}, **proposal(r,calibration)}
                   for r in tqdm(pool.itertuples(index=False), total=len(pool),
                                 desc="Tasarım | Referans önerileri", unit="kare")]
        scan = pd.DataFrame(records, columns=KEY+["auto_view","auto_pose","reference_torso_bearing_deg",
                    "reference_view_boundary_review","auto_reason","reference_frontal_plane_deviation_deg","reference_view_basis",
                    "reference_torso_tilt_deg","reference_heading_disagreement_deg"])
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
            or basis != VIEW_BASIS):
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
