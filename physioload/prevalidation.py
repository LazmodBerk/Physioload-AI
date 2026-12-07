"""Kanıta dayalı mühendislik ön doğrulama alt kümesi hazırlama araçları."""

from __future__ import annotations

from dataclasses import dataclass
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
    keys = (
        f"{row['dataset']}::{row['subject_id']}::{row['trial_id']}::{row['camera_id']}",
        f"{row['trial_id']}::{row['camera_id']}",
        f"{row['dataset']}::{row['camera_id']}",
    )
    return next((records[key] for key in keys if isinstance(records.get(key), dict)), {})


def _pose_record(row: pd.Series, records: Mapping[str, Any]) -> Mapping[str, Any]:
    keys = (f"{row['image_id']}::{int(row['sample_frame'])}", str(row["image_id"]), str(row["trial_id"]))
    return next((records[key] for key in keys if isinstance(records.get(key), dict)), {})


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
        view_label = _text(camera.get("label"))
        view_evidence = _text(camera.get("view_evidence"))
        alignment_evidence = _text(camera.get("alignment_evidence"))
        overlay_evidence = _text(camera.get("fit3d_overlay_evidence"))
        view_verified = bool(camera.get("view_verified") is True and view_evidence and view_label.lower() not in UNKNOWN)
        aligned = bool(camera.get("rgb_alignment_verified") is True and alignment_evidence)
        overlay = bool(camera.get("fit3d_overlay_verified") is True and overlay_evidence)
        reference_verified = aligned and (row["dataset"] != "Fit3D" or overlay)

        pose_label = _text(pose.get("label"))
        pose_evidence = _text(pose.get("evidence"))
        pose_verified = bool(
            pose.get("verified") is True
            and pose_evidence
            and pose_label.lower() not in UNKNOWN
            and not pose_label.lower().startswith("geometry_group")
        )
        records.append(
            {
                "view_label": view_label if view_verified else "unknown",
                "view_verified": view_verified,
                "view_evidence": view_evidence if view_verified else "",
                "view_deviation_deg": camera.get("deviation_deg", np.nan),
                "plane_valid": camera.get("plane_valid") if view_verified else False,
                "bilateral_comparable": camera.get("bilateral_comparable") if view_verified else False,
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

    eligible["_random"] = np.random.default_rng(seed).random(len(eligible))
    eligible = eligible.sort_values(
        ["dataset", "subject_id", "pose_label", "view_label", "split", "_random", "image_id", "sample_frame"],
        kind="stable",
    )
    strata = ["dataset", "subject_id", "pose_label", "view_label", "split"]
    queues = [group.index.tolist() for _, group in eligible.groupby(strata, sort=True, dropna=False)]
    chosen: list[int] = []
    while len(chosen) < min(target, len(eligible)) and queues:
        next_queues = []
        for queue in queues:
            if queue and len(chosen) < target:
                chosen.append(queue.pop(0))
            if queue:
                next_queues.append(queue)
        queues = next_queues
    selected = eligible.loc[chosen].drop(columns=["_random", "reference_available"]).reset_index(drop=True)
    return selected, _coverage(selected, target, min_subjects, min_poses, min_views), missing


def build_evidence_templates(frames: pd.DataFrame, destination: Path, *, limit: int = 300) -> tuple[Path, Path]:
    """İnsan incelemesi için boş şablonlar üretir; mevcut dosyaları değiştirmez."""

    destination.mkdir(parents=True, exist_ok=True)
    camera_path = destination / "camera_view_map.template.json"
    pose_path = destination / "pose_label_map.template.json"
    candidates = frames[frames["split"].isin(["train", "validation"])].head(limit)
    camera_entries: dict[str, Any] = {}
    pose_entries: dict[str, Any] = {}
    for row in candidates.itertuples(index=False):
        camera_key = f"{row.dataset}::{row.subject_id}::{row.trial_id}::{row.camera_id}"
        camera_entries.setdefault(camera_key, {
            "label": None, "view_verified": False, "view_evidence": None,
            "deviation_deg": None, "plane_valid": None, "bilateral_comparable": None,
            "rgb_alignment_verified": False, "alignment_evidence": None,
            "fit3d_overlay_verified": False, "fit3d_overlay_evidence": None,
        })
        pose_entries[f"{row.image_id}::{int(row.sample_frame)}"] = {
            "label": None, "verified": False, "evidence": None,
        }
    if not camera_path.exists():
        camera_path.write_text(json.dumps({"views": camera_entries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not pose_path.exists():
        pose_path.write_text(json.dumps({"pose_labels": pose_entries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return camera_path, pose_path


@dataclass(frozen=True)
class PrevalidationResult:
    selected: pd.DataFrame
    coverage: pd.DataFrame
    missing_evidence: pd.DataFrame
    selection_path: Path


def prepare_prevalidation(
    env: Any,
    *,
    camera_map_path: str | Path | None,
    pose_map_path: str | Path | None,
    target: int = 150,
    seed: int = 42,
) -> PrevalidationResult:
    """Mevcut 02 CSV'lerinden ön doğrulama seçimini günceller."""

    frames_path = env.interim_dir / "static_frames.csv"
    references_path = env.interim_dir / "validated_reference_landmarks.csv"
    if not frames_path.exists() or not references_path.exists():
        raise FileNotFoundError("Önce 02 çıktıları gerekli: static_frames.csv ve validated_reference_landmarks.csv")
    frames = pd.read_csv(frames_path)
    references = pd.read_csv(references_path, usecols=KEY)
    build_evidence_templates(frames, env.reference_review_dir)
    enriched = apply_validation_evidence(
        frames,
        load_evidence_map(camera_map_path),
        load_evidence_map(pose_map_path),
    )
    selected, coverage, missing = balanced_prevalidation_subset(
        enriched, references, target=target, seed=seed,
    )
    env.processed_dir.mkdir(parents=True, exist_ok=True)
    env.metrics_dir.mkdir(parents=True, exist_ok=True)
    selection_path = env.processed_dir / "prevalidation_selection.csv"
    selected.to_csv(selection_path, index=False)
    coverage_frame = pd.DataFrame([{"phase": "engineering_prevalidation", **coverage}])
    coverage_frame.to_csv(env.metrics_dir / "prevalidation_coverage.csv", index=False)
    missing.to_csv(env.metrics_dir / "prevalidation_missing_evidence.csv", index=False)
    enriched.to_csv(env.metrics_dir / "prevalidation_candidates.csv", index=False)
    return PrevalidationResult(selected, coverage_frame, missing, selection_path)
