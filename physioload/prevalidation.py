"""Kanıta dayalı mühendislik ön doğrulama alt kümesi hazırlama araçları."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import cv2
from physioload.landmarks import COMMON_LANDMARKS
from physioload.reference_projection import project_fit3d, project_mpi, finite_in_frame, FIT3D_JOINTS, MPI_JOINTS, REFERENCE_MAPPING_REVISION
from physioload.terminal import tqdm
from physioload.risk_profiles import independent_view_risk
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


KEY = ["image_id", "sample_frame"]
UNKNOWN = {"", "none", "unknown", "unknown_pose"}


def load_evidence_map(path: str | Path | None) -> dict[str, Any]:
    """Bir kanıt JSON'unu yükler; açıklama/örnek kayıtlarını veri saymaz."""

    if path is None or not str(path).strip():
        return {}
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Kanıt dosyası bulunamadı: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Kanıt dosyası JSON nesnesi olmalıdır: {source}")
    for wrapper in ("views", "camera_views", "labels", "pose_labels", "annotations"):
        if isinstance(payload.get(wrapper), dict):
            payload = payload[wrapper]
            break
    return {str(key): value for key, value in payload.items() if not str(key).startswith("_")}


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def _camera_record(row: pd.Series, records: Mapping[str, Any]) -> Mapping[str, Any]:
    key = f"{row['image_id']}::{int(row['sample_frame'])}"
    record = records.get(key, {})
    return record if isinstance(record, dict) else {}


def _pose_record(row: pd.Series, records: Mapping[str, Any]) -> Mapping[str, Any]:
    key = f"{row['image_id']}::{int(row['sample_frame'])}"
    record = records.get(key, {})
    return record if isinstance(record, dict) else {}


def apply_validation_evidence(
    frames: pd.DataFrame,
    camera_records: Mapping[str, Any],
    pose_records: Mapping[str, Any],
) -> pd.DataFrame:
    """Gerçek inceleme kayıtlarını adaylara uygular; kanıtsız bayrak kabul etmez."""

    required = {*KEY, "dataset", "subject_id", "trial_id", "camera_id", "split"}
    missing = sorted(required - set(frames.columns))
    if missing:
        raise ValueError(f"static_frames.csv gerekli sütunları eksik: {missing}")
    updated = frames.copy()
    records: list[dict[str, Any]] = []
    for _, row in updated.iterrows():
        camera = _camera_record(row, camera_records)
        pose = _pose_record(row, pose_records)
        def scoped(record):
            path = Path(_text(record.get("review_path")))
            token = hashlib.sha256(f"{row['image_id']}::{int(row['sample_frame'])}".encode()).hexdigest()[:24]
            return bool(record.get("reviewer") and record.get("method") and
                        path.is_file() and path.stem == token and
                        record.get("review_sha256") == hashlib.sha256(path.read_bytes()).hexdigest())
        camera_ok, pose_ok = scoped(camera), scoped(pose)
        view_label = _text(camera.get("label"))
        view_evidence = _text(camera.get("view_evidence"))
        alignment_evidence = _text(camera.get("alignment_evidence"))
        overlay_evidence = _text(camera.get("fit3d_overlay_evidence"))
        view_verified = bool(camera_ok and camera.get("view_verified") is True and view_evidence and view_label.lower() not in UNKNOWN)
        aligned = bool(camera_ok and camera.get("rgb_alignment_verified") is True and alignment_evidence)
        overlay = bool(camera_ok and camera.get("fit3d_overlay_verified") is True and overlay_evidence)
        reference_verified = aligned and (row["dataset"] != "Fit3D" or overlay)

        # Old overlay review is alignment evidence, not independent angle evidence.
        # Numerical view data are accepted only from the separate RGB-only
        # geometry review below.
        deviation = np.nan
        deviation_basis = ""
        deviation_source = "unavailable"

        pose_label = _text(pose.get("label"))
        pose_evidence = _text(pose.get("evidence"))
        pose_verified = bool(
            pose_ok and pose.get("verified") is True
            and pose_evidence
            and pose_label.lower() not in UNKNOWN
            and not pose_label.lower().startswith("geometry_group")
        )
        records.append(
            {
                "view_label": view_label if view_verified else "unknown",
                "view_verified": view_verified,
                "view_evidence": view_evidence if view_verified else "",
                "view_deviation_deg": deviation,
                "view_deviation_basis": deviation_basis,
                "view_deviation_source": deviation_source,
                "plane_valid": camera.get("plane_valid") if view_verified else False,
                "bilateral_legacy_review": bool(view_verified and camera.get("bilateral_comparable") is True),
                "bilateral_comparable": False,
                "bilateral_review_status": "unreviewed",
                "bilateral_review_evidence": "",
                "rgb_alignment_verified": aligned,
                "alignment_evidence": alignment_evidence if aligned else "",
                "fit3d_overlay_verified": overlay if row["dataset"] == "Fit3D" else False,
                "fit3d_overlay_evidence": overlay_evidence if overlay else "",
                "reference_verified": bool(reference_verified and row.get("rgb_readable", True)),
                "pose_label": pose_label if pose_verified else "unknown",
                "pose_label_verified": pose_verified,
                "pose_label_evidence": pose_evidence if pose_verified else "",
                "pose_label_source": "verified_manual" if pose_verified else "unknown",
            }
        )
    evidence = pd.DataFrame(records, index=updated.index)
    for column in evidence:
        updated[column] = evidence[column]
    return updated


def _coverage(rows: pd.DataFrame, target: int, min_subjects: int, min_poses: int, min_views: int) -> dict[str, Any]:
    result = {
        "target_images": int(target),
        "images": int(len(rows)),
        "subjects": int(rows["subject_id"].nunique()) if not rows.empty else 0,
        "verified_poses": int(rows["pose_label"].nunique()) if not rows.empty else 0,
        "verified_views": int(rows["view_label"].nunique()) if not rows.empty else 0,
        "datasets": ", ".join(sorted(rows["dataset"].unique())) if not rows.empty else "",
        "test_rows": int(rows["split"].eq("test").sum()) if not rows.empty else 0,
    }
    result["target_met"] = bool(
        result["images"] >= target
        and result["subjects"] >= min_subjects
        and result["verified_poses"] >= min_poses
        and result["verified_views"] >= min_views
        and result["test_rows"] == 0
    )
    return result


def balanced_prevalidation_subset(
    frames: pd.DataFrame,
    available_reference_keys: pd.DataFrame,
    *,
    target: int = 150,
    min_subjects: int = 5,
    min_poses: int = 3,
    min_views: int = 2,
    seed: int = 42,
    reserve: int = 0,
    extended: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Train/validation havuzundan deterministik, katmanlı bir pilot seçer."""

    reference_keys = available_reference_keys[KEY].drop_duplicates().assign(reference_available=True)
    pool = frames.merge(reference_keys, on=KEY, how="left", validate="one_to_one")
    pool["reference_available"] = pool["reference_available"].eq(True)
    mask = (
        pool["split"].isin(["train", "validation"])
        & pool["reference_available"].eq(True)
        & pool["reference_verified"].eq(True)
        & pool["pose_label_verified"].eq(True)
        & pool["view_verified"].eq(True)
        & pool.get("rgb_readable", pd.Series(True, index=pool.index)).eq(True)
    )
    eligible = pool.loc[mask].copy()
    missing = pool.loc[pool["split"].isin(["train", "validation"]) & ~mask, KEY + [
        "dataset", "subject_id", "trial_id", "camera_id", "split",
        "reference_available", "reference_verified", "pose_label_verified", "view_verified",
    ]].copy()
    missing["missing_reason"] = missing.apply(
        lambda row: ",".join(
            name for name, ok in (
                ("reference_landmarks", bool(row["reference_available"])),
                ("rgb_reference_evidence", bool(row["reference_verified"])),
                ("semantic_pose_evidence", bool(row["pose_label_verified"])),
                ("view_evidence", bool(row["view_verified"])),
            ) if not ok
        ), axis=1,
    )
    if eligible.empty:
        selected = eligible.drop(columns=["reference_available"], errors="ignore")
        return selected, _coverage(selected, target, min_subjects, min_poses, min_views), missing

    if extended:
        from physioload.design_extended import balanced_pick
        main = balanced_pick(eligible, target, seed)
        rest = eligible.merge(main[KEY].assign(_main=True), on=KEY, how="left")
        rest = rest[rest._main.isna()].drop(columns="_main")
        reserve_rows = balanced_pick(rest, reserve, seed+1) if reserve else rest.iloc[:0]
        selected = pd.concat([main,reserve_rows],ignore_index=True).drop(columns="reference_available")
        return selected, _coverage(main, target, min_subjects, min_poses, min_views), missing
    eligible["_random"] = np.random.default_rng(seed).random(len(eligible))
    eligible = eligible.sort_values(
        ["dataset", "subject_id", "pose_label", "view_label", "split", "_random", "image_id", "sample_frame"],
        kind="stable",
    )
    strata = ["dataset", "subject_id", "pose_label", "view_label", "split"]
    queues = [group.index.tolist() for _, group in eligible.groupby(strata, sort=True, dropna=False)]
    chosen: list[int] = []
    while len(chosen) < min(target + reserve, len(eligible)) and queues:
        next_queues = []
        for queue in queues:
            if queue and len(chosen) < target + reserve:
                chosen.append(queue.pop(0))
            if queue:
                next_queues.append(queue)
        queues = next_queues
    selected = eligible.loc[chosen].drop(columns=["_random", "reference_available"]).reset_index(drop=True)
    return selected, _coverage(selected, target, min_subjects, min_poses, min_views), missing


def project_candidate(row, maximum_error=10.0):
    """Recreate only the requested reference frame, never rerun the static scan."""
    frame = int(row.sample_frame)
    indices = np.asarray([frame])
    if row.dataset == "Fit3D":
        xy, _ = project_fit3d(row.reference_path, row.camera_path, indices)
        mapping = FIT3D_JOINTS
    else:
        xy, error = project_mpi(row.reference_path, row.camera_path, row.camera_id, indices, maximum_error)
        if not np.isfinite(error[0]) or error[0] > maximum_error:
            raise ValueError("MPI projection consistency failed")
        mapping = MPI_JOINTS
    xy[~finite_in_frame(xy, int(row.width), int(row.height))] = np.nan
    points = []
    for landmark in COMMON_LANDMARKS:
        point = xy[0, mapping[landmark]] if landmark in mapping else np.array([np.nan, np.nan])
        points.append(dict(image_id=row.image_id, sample_frame=frame, landmark=landmark,
                           x=float(point[0]), y=float(point[1]), observed=bool(np.isfinite(point).all())))
    return points


def _balanced_queue(frames, limit, seed=42, splits=("train", "validation")):
    pool = frames[frames.split.isin(splits) & frames.rgb_readable.eq(True)].copy()
    pool["_order"] = np.random.default_rng(seed).random(len(pool))
    pool = pool.sort_values("_order")
    pool["_within_trial_camera"] = pool.groupby(["dataset","subject_id","trial_id","camera_id"]).cumcount()
    pool = pool.sort_values(["_within_trial_camera","_order"])
    groups = [list(g.index) for _, g in pool.groupby(["dataset","subject_id"], sort=True)]
    chosen = []
    while groups and len(chosen) < limit:
        for group in groups:
            if group and len(chosen) < limit:
                chosen.append(group.pop(0))
        groups = [g for g in groups if g]
    return pool.loc[chosen].drop(columns=["_order","_within_trial_camera"])


def build_evidence_templates(frames, destination, *, limit=300, maximum_error=10.0, splits=("train", "validation")):
    """Frame-specific RGB + overlay pairs for independent review; no auto approvals."""
    destination.mkdir(parents=True, exist_ok=True)
    review_dir = destination / "frame_evidence"
    review_dir.mkdir(exist_ok=True)
    camera_path = destination / "camera_view_map.template.json"
    pose_path = destination / "pose_label_map.template.json"
    camera_entries = load_evidence_map(camera_path) if camera_path.exists() else {}
    pose_entries = load_evidence_map(pose_path) if pose_path.exists() else {}
    review_rows = []
    from physioload.design_extended import is_extended, ranked_queue
    extended = is_extended(__import__("os").environ.get("PHYSIOLOAD_PROCESSED_VERSION", "v1"))
    queue = ranked_queue(frames, destination, limit) if extended else _balanced_queue(frames, limit, splits=splits)
    for row in tqdm(queue.itertuples(index=False), desc="02 | Kare kanıtı", unit="kare"):
        key = f"{row.image_id}::{int(row.sample_frame)}"
        token = hashlib.sha256(key.encode()).hexdigest()[:24]
        path = review_dir / f"{token}.jpg"
        try:
            if not path.exists():
                if row.source_kind == "video":
                    capture = cv2.VideoCapture(row.image_path)
                    try:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, int(row.sample_frame))
                        ok, rgb = capture.read()
                        if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != int(row.sample_frame)+1:
                            raise ValueError("frame read failed")
                    finally:
                        capture.release()
                else:
                    rgb = cv2.imread(row.image_path)
                if rgb is None or rgb.shape[:2] != (int(row.height), int(row.width)):
                    raise ValueError("RGB resolution mismatch")
                overlay = rgb.copy()
                for p in project_candidate(row, maximum_error):
                    if p["observed"]:
                        cv2.circle(overlay, (round(p["x"]),round(p["y"])), 5, (0,255,255), -1)
                        cv2.putText(overlay,p["landmark"],(round(p["x"])+5,round(p["y"])),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,255,255),1)
                if not cv2.imwrite(str(path), np.concatenate([rgb,overlay], axis=1)):
                    raise OSError("review image write failed")
            common = {"review_path": str(path), "review_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "reviewer": None, "method": None}
            camera_entries.setdefault(key, {**common, "label": None, "view_verified": False,
                "view_evidence": None, "deviation_deg": None, "plane_valid": None,
                "bilateral_comparable": None, "rgb_alignment_verified": False,
                "alignment_evidence": None, "fit3d_overlay_verified": False, "fit3d_overlay_evidence": None})
            pose_entries.setdefault(key, {**common, "label": None, "verified": False, "evidence": None})
            review_rows.append(dict(image_id=row.image_id,sample_frame=row.sample_frame,dataset=row.dataset,
                subject_id=row.subject_id,trial_id=row.trial_id,camera_id=row.camera_id,review_path=str(path),status="review_required"))
        except (ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as exc:
            review_rows.append(dict(image_id=row.image_id,sample_frame=row.sample_frame,dataset=row.dataset,
                subject_id=row.subject_id,trial_id=row.trial_id,camera_id=row.camera_id,status=str(exc)))
    camera_path.write_text(json.dumps({"views":camera_entries},ensure_ascii=False,indent=2)+"\n")
    pose_path.write_text(json.dumps({"pose_labels":pose_entries},ensure_ascii=False,indent=2)+"\n")
    pd.DataFrame(review_rows).to_csv(destination/"frame_evidence_queue.csv",index=False)
    return camera_path, pose_path


@dataclass(frozen=True)
class PrevalidationResult:
    selected: pd.DataFrame
    coverage: pd.DataFrame
    missing_evidence: pd.DataFrame
    selection_path: Path
    reference_path: Path


def prepare_prevalidation(
    env: Any,
    *,
    camera_map_path: str | Path | None,
    pose_map_path: str | Path | None,
    target: int = 150,
    seed: int = 42,
    reserve: int = 50,
    automatic: bool = False,
) -> PrevalidationResult:
    """Mevcut 02 CSV'lerinden ön doğrulama seçimini günceller."""

    frames_path = env.interim_dir / "static_frames.csv"
    references_path = env.interim_dir / "validated_reference_landmarks.csv"
    if not frames_path.exists() or not references_path.exists():
        raise FileNotFoundError("Önce 02 çıktıları gerekli: static_frames.csv ve validated_reference_landmarks.csv")
    frames = pd.read_csv(frames_path)
    if "reference_mapping_revision" not in frames or not frames.reference_mapping_revision.eq(REFERENCE_MAPPING_REVISION).all():
        raise RuntimeError("Eski sağ-sol eşlemesi: 02a referans yenileme hücresini veya tam 02 çalıştırın.")
    if target < 150 or reserve < 0:
        raise ValueError("scientific pilot requires at least 150 images and nonnegative reserve")
    from physioload_env import read_manifest
    manifest = read_manifest(env.interim_dir / ("static_protocol_" + REFERENCE_MAPPING_REVISION)) or {}
    maximum_error = float(manifest.get("params", {}).get("max_projection_error_px", 10.0))
    queue_path = env.reference_review_dir / "frame_evidence_queue.csv"
    from physioload.design_extended import is_extended, coverage_table
    extended = is_extended(env.processed_version)
    if automatic and not extended:
        raise ValueError("Automatic screening is restricted to the extended design pilot")
    if automatic:
        from physioload.design_orientation_reset import reset_orientation_once
        reset_orientation_once(env)
    review_limit = int(__import__("os").environ.get("PHYSIOLOAD_REVIEW_LIMIT", "1200" if extended else "300"))
    if queue_path.is_file():
        review_limit = max(review_limit, len(pd.read_csv(queue_path)))
    build_evidence_templates(frames, env.reference_review_dir, limit=review_limit, maximum_error=maximum_error)
    # When 02a has an actual manual journal, regenerate both maps from the
    # authoritative decisions instead of silently reverting to blank templates.
    if not camera_map_path and not pose_map_path and (env.reference_review_dir / "manual_review_journal.json").is_file():
        from physioload.reference_review import ReviewSession
        camera_map_path, pose_map_path = ReviewSession(env.reference_review_dir).export()
    camera_map_path = camera_map_path or env.reference_review_dir / "camera_view_map.template.json"
    pose_map_path = pose_map_path or env.reference_review_dir / "pose_label_map.template.json"
    # Require evidence to be from this exact revision, not a valid old overlay.
    def current_records(path):
        records = load_evidence_map(path)
        root = (env.reference_review_dir / "frame_evidence").resolve()
        return {k: v for k, v in records.items() if isinstance(v, dict)
                and Path(str(v.get("review_path") or ".")).resolve().parent == root}
    camera_records, pose_records = current_records(camera_map_path), current_records(pose_map_path)
    automatic_records = {}
    if automatic:
        from physioload.reference_review import ReviewSession
        from physioload.design_auto_review import screen_queue, screen_maps
        screen_session = ReviewSession(env.reference_review_dir)
        automatic_records = screen_queue(screen_session, frames, maximum_error)
        auto_cameras, auto_poses = screen_maps(automatic_records)
        manual_only = __import__("os").environ.get("PHYSIOLOAD_EXTENDED_MANUAL_ONLY","0") == "1"
        if manual_only:
            auto_cameras, auto_poses = {}, {}
        # Human decisions, including rejections, always override the machine.
        manual_keys = set(screen_session.records)
        camera_records = {**auto_cameras, **{k:v for k,v in camera_records.items() if k in manual_keys}}
        pose_records = {**auto_poses, **{k:v for k,v in pose_records.items() if k in manual_keys}}
    enriched = apply_validation_evidence(frames, camera_records, pose_records)
    if automatic:
        keys = enriched.image_id.astype(str)+"::"+enriched.sample_frame.astype(int).astype(str)
        enriched["automatic_screen_status"] = keys.map(lambda k: automatic_records.get(k,{}).get("status","not_screened"))
        enriched["selection_review_source"] = keys.map(lambda k: "manual" if k in manual_keys else
            ("automatic_screen" if k in auto_cameras else "unreviewed"))
        enriched.loc[enriched.selection_review_source.eq("automatic_screen") & enriched.pose_label_verified,
                     "pose_label_source"] = "automatic_reference_rgb_screen"
        audit_rows = [dict(key=k, **{x:r.get(x) for x in ("status","alignment","visibility","plane","bilateral","pose","view","notes",
                     "median_normalized_distance","max_normalized_distance","person_score","device")})
                      for k,r in automatic_records.items()]
        env.metrics_dir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(audit_rows).to_csv(env.metrics_dir/"automatic_review_screen.csv",index=False)
    # Independently reviewed geometry is joined by the same hash-verified frame
    # identity; neither reference landmarks nor reference errors enter risk.
    from physioload.reference_review import ReviewSession
    from physioload.independent_geometry_review import load_geometry_records, REVIEW_FILENAME
    geometry = {}
    if (env.reference_review_dir / REVIEW_FILENAME).is_file():
        geometry = load_geometry_records(ReviewSession(env.reference_review_dir))
    for index, row in enriched.iterrows():
        record = geometry.get(f"{row.image_id}::{int(row.sample_frame)}")
        if not record or not bool(row.view_verified):
            continue
        enriched.loc[index, "bilateral_review_status"] = record["bilateral"]
        enriched.loc[index, "bilateral_review_evidence"] = record["notes"]
        enriched.loc[index, "bilateral_comparable"] = (
            record["bilateral"] == "yes" and bool(row.plane_valid))
        degree, source, basis = (record.get("deviation_deg"), record.get("deviation_source"),
                                 record.get("deviation_basis"))
        if np.isfinite(independent_view_risk(degree, source, basis)):
            enriched.loc[index, "view_deviation_deg"] = float(degree)
            enriched.loc[index, "view_deviation_source"] = source
            enriched.loc[index, "view_deviation_basis"] = basis
    confirmed = enriched[enriched.split.isin(["train","validation"]) & enriched.reference_verified.eq(True)
                         & enriched.view_verified.eq(True) & enriched.pose_label_verified.eq(True)]
    rows = []
    failures = []
    view_geometry_audit = []
    for row in tqdm(confirmed.itertuples(index=False), desc="02 | Doğrulanan referansları oluştur", unit="kare"):
        try:
            projected = project_candidate(row, maximum_error)
            observed = {p["landmark"] for p in projected if p["observed"]}
            triples = [("left_hip","left_knee","left_ankle"),("right_hip","right_knee","right_ankle"),
                       ("left_shoulder","left_elbow","left_wrist"),("right_shoulder","right_elbow","right_wrist")]
            if not any(set(triple)<=observed for triple in triples):
                raise ValueError("no reference joint angle")
            rows.extend(projected)
            view_geometry_audit.append({
                "image_id": row.image_id, "sample_frame": row.sample_frame,
                "dataset": row.dataset, "view_label": row.view_label,
                "view_deviation_deg": row.view_deviation_deg,
                "view_deviation_source": row.view_deviation_source,
                "view_deviation_basis": row.view_deviation_basis,
                "bilateral_review_status": row.bilateral_review_status,
                "bilateral_comparable": row.bilateral_comparable,
            })
        except (ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as exc:
            failures.append({"image_id":row.image_id,"sample_frame":row.sample_frame,"reason":str(exc)})
    references = pd.DataFrame(rows,columns=KEY+["landmark","x","y","observed"])
    pool, _, missing = balanced_prevalidation_subset(
        enriched, references, target=target, seed=seed, reserve=reserve, extended=extended,
    )
    selected = pool.iloc[:target].copy()
    reserve_rows = pool.iloc[target:target + reserve].copy()
    coverage = _coverage(selected, target, 5, 3, 2)
    if extended:
        # B is deliberately unavailable in this design experiment. Reference angles
        # are saved in proposals, never in independent view_deviation fields.
        for table in (selected, reserve_rows):
            table["view_deviation_deg"] = np.nan
            table["view_deviation_source"] = "unavailable"
            table["view_deviation_basis"] = ""
        env.metrics_dir.mkdir(parents=True, exist_ok=True)
        coverage_table(selected,target).to_csv(env.metrics_dir/"extended_design_main_balance.csv",index=False)
        coverage_table(reserve_rows,reserve).to_csv(env.metrics_dir/"extended_design_reserve_balance.csv",index=False)
        from physioload.design_extended import selection_reference_audit
        selection_reference_audit(selected, reserve_rows, env.reference_review_dir).to_csv(
            env.metrics_dir / "extended_design_reference_orientation.csv", index=False)
        coverage["five_views_met"] = set(("front","front_oblique","side","back_oblique","back")) <= set(selected.view_label)
        coverage["four_target_poses_met"] = set(("standing","arms_raised","seated","squat")) <= set(selected.pose_label)
        coverage["validation_people_met"] = selected.loc[selected.split.eq("validation"),"subject_id"].nunique() >= 3
        coverage["target_met"] = bool(coverage["target_met"] and coverage["validation_people_met"])
        if automatic:
            from physioload.design_auto_review import audit_selection
            coverage.update(audit_selection(selected,reserve_rows,screen_session,automatic_records,env.metrics_dir))
            from physioload.design_extended import REVISION, POSE_REVISION
            coverage["reference_orientation_revision"] = REVISION
            coverage["pose_proposal_revision"] = POSE_REVISION
            coverage["automatic_screen_pass"] = sum(r.get("status")=="screen_pass" for r in automatic_records.values())
            coverage["automatic_screen_pending"] = sum(r.get("status")!="screen_pass" for r in automatic_records.values())
            coverage["automatic_selected"] = int(selected.selection_review_source.eq("automatic_screen").sum())
        else:
            coverage["automatic_audit_met"] = False
    coverage["reserve_target"] = int(reserve)
    coverage["reserve_images"] = int(len(reserve_rows))
    coverage["reserve_met"] = bool(len(reserve_rows) >= reserve)
    coverage["both_datasets"] = set(selected.dataset) == {"Fit3D", "MPI-INF-3DHP"}
    coverage["with_view_deviation"] = int(selected.view_deviation_deg.notna().sum())
    coverage["reference_assisted_view_deviation"] = 0
    coverage["bilateral_reviewed"] = int(selected.bilateral_review_status.ne("unreviewed").sum())
    coverage["bilateral_comparable"] = int(selected.bilateral_comparable.eq(True).sum())
    coverage["reserve_bilateral_comparable"] = int(reserve_rows.bilateral_comparable.eq(True).sum())
    coverage["validation_subjects"] = int(selected.loc[selected.split.eq("validation"), "subject_id"].nunique())
    coverage["reserve_with_view_deviation"] = int(reserve_rows.view_deviation_deg.notna().sum())
    coverage["view_deviation_complete"] = bool(len(selected) == target and coverage["with_view_deviation"] == target)
    coverage["target_met"] = bool(coverage["target_met"] and coverage["reserve_met"] and coverage["both_datasets"])
    env.processed_dir.mkdir(parents=True, exist_ok=True)
    reserve_rows.to_csv(env.processed_dir / "prevalidation_reserve.csv", index=False)
    references.merge(reserve_rows[KEY], on=KEY, how="inner", validate="many_to_one").to_csv(
        env.processed_dir / "prevalidation_reserve_reference_landmarks.csv", index=False)
    reference_path = env.processed_dir / "prevalidation_reference_landmarks.csv"
    env.processed_dir.mkdir(parents=True,exist_ok=True)
    env.metrics_dir.mkdir(parents=True,exist_ok=True)
    references.merge(selected[KEY],on=KEY,how="inner",validate="many_to_one").to_csv(reference_path,index=False)
    pd.DataFrame(failures,columns=KEY+["reason"]).to_csv(env.metrics_dir/"prevalidation_projection_failures.csv",index=False)
    pd.DataFrame(view_geometry_audit, columns=KEY+["dataset", "view_label", "view_deviation_deg",
        "view_deviation_source", "view_deviation_basis", "bilateral_review_status", "bilateral_comparable"]).to_csv(
        env.metrics_dir/"prevalidation_view_geometry_audit.csv", index=False)
    env.processed_dir.mkdir(parents=True, exist_ok=True)
    env.metrics_dir.mkdir(parents=True, exist_ok=True)
    selection_path = env.processed_dir / "prevalidation_selection.csv"
    selected.to_csv(selection_path, index=False)
    coverage_frame = pd.DataFrame([{"phase": "engineering_prevalidation", "reference_mapping_revision": REFERENCE_MAPPING_REVISION, **coverage}])
    coverage_frame.to_csv(env.metrics_dir / "prevalidation_coverage.csv", index=False)
    missing.to_csv(env.metrics_dir / "prevalidation_missing_evidence.csv", index=False)
    enriched.to_csv(env.metrics_dir / "prevalidation_candidates.csv", index=False)
    return PrevalidationResult(selected, coverage_frame, missing, selection_path, reference_path)
