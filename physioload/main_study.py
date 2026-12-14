"""Auditable main-study preparation. Never fabricates evidence or approvals."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from importlib.metadata import version
from physioload.prevalidation import (KEY, apply_validation_evidence,
    build_evidence_templates, load_evidence_map, project_candidate)
from physioload.reference_review import ReviewSession, atomic_json
from physioload.independent_geometry_review import load_geometry_records, REVIEW_FILENAME
from physioload.risk_profiles import independent_view_risk, RISK_PROTOCOL_REVISION
from physioload.reference_projection import REFERENCE_MAPPING_REVISION
from physioload.validation_calibration import assert_subject_disjoint
from physioload_env import read_manifest, write_manifest

DATASETS = {"Fit3D", "MPI-INF-3DHP"}
MAIN_VERSION = "v1_main"
STATIC_FIELDS = ("stride", "minimum_duration_s", "max_landmark_diagonals_per_s",
                 "max_angle_deg_per_s", "max_projection_error_px", "mpi_image_index_base")
ANGLE_TRIPLES = (("left_hip","left_knee","left_ankle"),
                 ("right_hip","right_knee","right_ankle"),
                 ("left_shoulder","left_elbow","left_wrist"),
                 ("right_shoulder","right_elbow","right_wrist"))


def main_static_approval(env, protocol, inventory):
    """Verify the completed v1 development pilot and unchanged static criteria."""
    if env.processed_version == "v1":
        raise ValueError("Ana deney için v1_main gibi ayrı bir sürüm kullanın.")
    if not protocol["confirmed_on_development"]:
        raise ValueError("Statik eşikler için gerçek danışman onayı ve gerekçe gerekli.")
    pilot = env.with_version("v1")
    coverage = pd.read_csv(pilot.metrics_dir / "prevalidation_coverage.csv").iloc[0]
    selected = pd.read_csv(pilot.processed_dir / "prevalidation_selection.csv")
    previous = read_manifest(pilot.interim_dir / ("static_protocol_" + REFERENCE_MAPPING_REVISION))["params"]
    if not bool(coverage.target_met) or len(selected) < 150:
        raise ValueError("Tamamlanmış v1 pilotu gerekli.")
    if any(protocol[k] != previous[k] for k in STATIC_FIELDS):
        raise ValueError("Statik ölçütler pilotla aynı değil; değişiklikleri yalnız geliştirmede doğrulayın.")
    assert_subject_disjoint(inventory)
    assert_subject_disjoint(selected)
    people = inventory[["subject_id","split"]].drop_duplicates()
    pilot_people = selected[["subject_id","split"]].drop_duplicates()
    matches = pilot_people.merge(people, on=["subject_id","split"])
    if len(matches) != len(pilot_people) or selected.split.eq("test").any():
        raise ValueError("Pilot ve ana deney kişi ayrımı farklı; test sızıntısı riski.")
    return {"images":len(selected), "subjects":selected.subject_id.nunique(),
            "verified_poses":selected.pose_label.nunique(), "verified_views":selected.view_label.nunique(),
            "source":"v1_verified_prevalidation"}


def build_main_queue(env, limit=2500):
    """Independent workspace, separate from the 700-frame pilot."""
    if env.processed_version == "v1":
        raise ValueError("v1 pilotunu korumak için ayrı ana deney sürümü zorunlu.")
    frames = pd.read_csv(env.interim_dir / "static_frames.csv")
    assert_subject_disjoint(frames)
    if not frames.split.eq("test").any():
        raise ValueError("02 ana deney taraması test adaylarını içermiyor.")
    protocol = read_manifest(env.calibrators_dir / ("static_protocol_lock_" + REFERENCE_MAPPING_REVISION))["params"]
    if not protocol["confirmed_on_development"]:
        raise ValueError("Statik protokol kilidi eksik.")
    if int(limit) < 1000:
        raise ValueError("Ana deney inceleme limiti en az 1000 olmalı.")
    queue_path = env.reference_review_dir / "frame_evidence_queue.csv"
    if queue_path.exists():
        limit = max(int(limit), len(pd.read_csv(queue_path)))
    from physioload.auto_main_selection import is_auto_version, ranked_evidence_queue
    ordered = (ranked_evidence_queue(frames, env.reference_review_dir, int(limit))
               if is_auto_version(env.processed_version) else None)
    build_evidence_templates(frames, env.reference_review_dir, limit=int(limit),
        maximum_error=protocol["max_projection_error_px"], splits=("train","validation","test"),
        ordered_frames=ordered)
    session = ReviewSession(env.reference_review_dir)
    # Reuse only byte-identical development evidence. Test rows cannot be imported.
    old_dir = env.with_version("v1").reference_review_dir
    if (old_dir / "frame_evidence_queue.csv").is_file() and (old_dir / "manual_review_journal.json").is_file():
        old = ReviewSession(old_dir)
        old_geometry = load_geometry_records(old) if (old_dir / REVIEW_FILENAME).is_file() else {}
        development = frames.loc[frames.split.isin(["train","validation"])]
        allowed = set(development.image_id.astype(str)+"::"+development.sample_frame.astype(int).astype(str))
        shared = allowed.intersection(session.rows.key).intersection(old.rows.key).intersection(old.records)
        journal = dict(session.records)
        from physioload.reference_review import read_json
        geo_path = session.directory / REVIEW_FILENAME
        geometry = read_json(geo_path, {"schema":1,"records":{}})
        copied = 0
        for key in sorted(shared):
            if key in journal:
                continue
            try:
                _, new_path, _, new_digest = session.evidence(key)
                _, _, _, old_digest = old.evidence(key)
                if new_digest != old_digest or old.records[key]["review_sha256"] != old_digest:
                    continue
                journal[key] = dict(old.records[key], review_path=str(new_path))
                if key in old_geometry and key not in geometry["records"]:
                    geometry["records"][key] = old_geometry[key]
                copied += 1
            except (ValueError, OSError, KeyError, IndexError):
                continue
        if copied:
            atomic_json(session.journal, {"schema":1,"records":journal})
            if geometry["records"]:
                atomic_json(geo_path, geometry)
            print(f"Pilotun byte-identical {copied} incelemesi taşındı; test kayıtları taşınmadı.")
            session = ReviewSession(env.reference_review_dir)
    return session


def main_coverage(rows):
    result = []
    for scope, g in [("all", rows), *[(s, rows[rows.split.eq(s)]) for s in ("train","validation","test")]]:
        result.append(dict(scope=scope, images=len(g), subjects=g.subject_id.nunique(),
            poses=g.pose_label.nunique(), views=g.view_label.nunique(),
            datasets=",".join(sorted(g.dataset.unique())),
            bilateral_comparable=int(g.bilateral_comparable.eq(True).sum()),
            with_B=int(g.view_deviation_deg.notna().sum())))
    out = pd.DataFrame(result)
    a,v,t = (out.set_index("scope").loc[x] for x in ("all","validation","test"))
    # 1000 / 10 are proposal-wide targets. Three held-out people is a
    # conservative operational floor, not a statistical power guarantee.
    ready = bool(a.images >= 1000 and a.subjects >= 10 and a.poses >= 3 and a.views >= 2
             and set(rows.dataset) == DATASETS and v.subjects >= 3
             and t.subjects >= 3 and t.poses >= 3 and t.views >= 2)
    out["target_met"] = ready
    return out


def prepare_main_selection(env):
    """Use all actually reviewed, reference-paired candidates; no model errors for selection."""
    if env.processed_version == "v1":
        raise ValueError("Ana deney v1 pilotunun üzerine yazamaz.")
    frames = pd.read_csv(env.interim_dir / "static_frames.csv")
    if frames.duplicated(KEY).any() or not frames.reference_mapping_revision.eq(REFERENCE_MAPPING_REVISION).all():
        raise ValueError("Invalid static frame identities or mapping revision")
    assert_subject_disjoint(frames)
    session = ReviewSession(env.reference_review_dir)
    camera, pose = session.export()
    selected = apply_validation_evidence(frames, load_evidence_map(camera), load_evidence_map(pose))
    geometry = load_geometry_records(session) if (session.directory / REVIEW_FILENAME).exists() else {}
    for i, row in selected.iterrows():
        record = geometry.get(f"{row.image_id}::{int(row.sample_frame)}")
        if record and row.view_verified:
            selected.loc[i, "bilateral_review_status"] = record["bilateral"]
            selected.loc[i, "bilateral_review_evidence"] = record["notes"]
            selected.loc[i, "bilateral_comparable"] = record["bilateral"] == "yes" and bool(row.plane_valid)
            degree, source, basis = (record.get("deviation_deg"), record.get("deviation_source"), record.get("deviation_basis"))
            if np.isfinite(independent_view_risk(degree, source, basis)):
                selected.loc[i, "view_deviation_deg"] = float(degree)
                selected.loc[i, "view_deviation_source"] = source
                selected.loc[i, "view_deviation_basis"] = basis
    candidate = selected.reference_verified.eq(True) & selected.view_verified.eq(True) & selected.pose_label_verified.eq(True) & selected.rgb_readable.eq(True)
    protocol = read_manifest(env.calibrators_dir / ("static_protocol_lock_" + REFERENCE_MAPPING_REVISION))["params"]
    from physioload.terminal import tqdm
    rows, failures, valid = [], [], []
    for index, row in tqdm(selected.loc[candidate].iterrows(), total=int(candidate.sum()), desc="02b | Referans doğrulama"):
        try:
            points = project_candidate(row, protocol["max_projection_error_px"])
            observed = {p["landmark"] for p in points if p["observed"]}
            if not any(set(triple) <= observed for triple in ANGLE_TRIPLES):
                raise ValueError("no_reference_joint_angle")
            valid.append(index)
            rows.extend(points)
        except (ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as exc:
            failures.append(dict(image_id=row.image_id, sample_frame=row.sample_frame, reason=str(exc)))
    final = selected.loc[valid].copy()
    from physioload.auto_main_selection import (is_auto_version, balanced_pick,
        attach_reference_metadata, automatic_coverage_ok, view_coverage)
    auto_mode = is_auto_version(env.processed_version)
    if auto_mode:
        audited = attach_reference_metadata(final, session)
        audited.to_csv(env.metrics_dir / "main_reference_view_audit.csv", index=False)
        final = balanced_pick(audited[audited.reference_view_usable.eq(True)].copy())
        valid = final.index.tolist()
        view_coverage(final).to_csv(env.metrics_dir / "main_five_view_coverage.csv", index=False)

    # Require exact subject split even when pilot and main share development people.
    assert_subject_disjoint(final)
    refs = pd.DataFrame(rows, columns=KEY+["landmark","x","y","observed"])
    if auto_mode:
        refs = refs.merge(final[KEY], on=KEY, how="inner", validate="many_to_one")
    if refs.duplicated(KEY+["landmark"]).any():
        raise ValueError("Duplicate reference landmarks")
    coverage = main_coverage(final)
    if auto_mode:
        coverage["five_view_target_met"] = automatic_coverage_ok(final)
        coverage["target_met"] = coverage.target_met & coverage.five_view_target_met
    selected["eligible_review"] = candidate
    selected["included_main"] = selected.index.isin(valid)
    selected.to_csv(env.metrics_dir / "main_candidate_audit.csv", index=False)
    pd.DataFrame(failures, columns=KEY+["reason"]).to_csv(env.metrics_dir / "main_projection_failures.csv", index=False)
    coverage.to_csv(env.metrics_dir / "main_selection_coverage.csv", index=False)
    if auto_mode and (env.processed_dir / "main_selection_status.json").exists():
        previous = json.loads((env.processed_dir / "main_selection_status.json").read_text())
        if previous.get("target_met"):
            if not bool(coverage.target_met.iloc[0]):
                raise ValueError("Frozen selection no longer satisfies coverage; use a new version.")
            for filename, table in (("main_selection.csv", final), ("main_reference_landmarks.csv", refs)):
                existing = env.processed_dir / filename
                if not existing.is_file() or existing.read_bytes() != table.to_csv(index=False).encode("utf-8"):
                    raise ValueError("Frozen automatic selection differs; use a new v2_main_auto_5view_* version.")
    if not bool(coverage.target_met.iloc[0]):
        atomic_json(env.processed_dir / "main_selection_status.json", {"target_met":False})
        return coverage
    final.to_csv(env.processed_dir / "main_selection.csv", index=False)
    refs.to_csv(env.processed_dir / "main_reference_landmarks.csv", index=False)
    atomic_json(env.processed_dir / "main_selection_status.json", {"target_met":True,
        "selection_sha256":digest(env.processed_dir/"main_selection.csv"),
        "reference_sha256":digest(env.processed_dir/"main_reference_landmarks.csv")})
    return coverage


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_main_inputs(env):
    path = env.processed_dir / "main_selection_status.json"
    status = json.loads(path.read_text())
    if not status.get("target_met") or status["selection_sha256"] != digest(env.processed_dir/"main_selection.csv") or status["reference_sha256"] != digest(env.processed_dir/"main_reference_landmarks.csv"):
        raise ValueError("02b main seçim hedefi veya dosya bütünlüğü sağlanmadı.")
    selected = pd.read_csv(env.processed_dir/"main_selection.csv")
    assert_subject_disjoint(selected)
    from physioload.auto_main_selection import is_auto_version, automatic_coverage_ok
    if not bool(main_coverage(selected).target_met.iloc[0]) or (is_auto_version(env.processed_version) and not automatic_coverage_ok(selected)):
        raise ValueError("Ana deney kapsamı yetersiz.")
    return selected


def export_development_lock(path, payload, features, weights_path, commit):
    """Only approved development runs can export the immutable test input."""
    if features.split.eq("test").any() or not payload["config"]["confirmed_on_development"]:
        raise ValueError("Only approved development-only calibration can be frozen.")
    data = dict(payload)
    data["development_subjects"] = sorted(features.subject_id.unique().tolist())
    data["weight_identity"] = json.loads(Path(weights_path).read_text())
    data["development_commit"] = commit
    data["selection_split"] = "validation"
    data["runtime_versions"] = {name: version(name) for name in ("mediapipe","rtmlib","onnxruntime","numpy","pandas")}
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError("Existing approved lock differs; archive it and explicitly choose a new lock path before test.")
        return
    atomic_json(path, data)


def read_frozen_lock(path, features, weights_path, expected_config=None, expected_commit=None):
    lock = json.loads(Path(path).read_text())
    if (lock.get("risk_protocol_revision") != RISK_PROTOCOL_REVISION
            or not lock["config"]["confirmed_on_development"]
            or lock.get("selection_split") != "validation"
            or not lock.get("development_subjects")):
        raise ValueError("Güncel onaylı geliştirme kilidi gerekli.")
    if expected_commit is not None and lock.get("development_commit") != expected_commit:
        raise ValueError("Main code revision must match the approved development lock.")
    runtime = {name: version(name) for name in ("mediapipe","rtmlib","onnxruntime","numpy","pandas")}
    if lock.get("runtime_versions") != runtime:
        raise ValueError("Development and main runtime package versions differ.")
    test_people = set(features.loc[features.split.eq("test"), "subject_id"])
    if not test_people or test_people.intersection(lock["development_subjects"]):
        raise ValueError("Frozen calibration/test subject overlap or missing test.")
    def hashes(data):
        return {name: sorted(entry["artifact_sha256"].values()) for name,entry in data.items()}
    old, new = hashes(lock["weight_identity"]), hashes(json.loads(Path(weights_path).read_text()))
    if old != new or not old or any(not values for values in old.values()):
        raise ValueError("Model ağırlıkları geliştirme ve test arasında farklı veya doğrulanmamış.")
    if expected_config:
        for key in ("severe_degree","sensitivity_degree_full_risk","sensitivity_normalized_full_risk",
                    "view_full_risk_deg","minimum_coverage","coverage_fractions","fixed_pilot_acceptance_risk"):
            if lock["config"][key] != expected_config[key]:
                raise ValueError("Risk protokolü kilitten farklı: " + key)
    return lock
