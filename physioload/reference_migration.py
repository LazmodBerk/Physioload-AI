"""One-time pilot-only migration: MPI leg names, not new static selection."""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from physioload.reference_projection import KEY, REFERENCE_MAPPING_REVISION, PREVIOUS_MAPPING_REVISION
from physioload.reference_review import atomic_json, read_json
from physioload.prevalidation import prepare_prevalidation


LEG_SWAP = {f"{side}_{joint}": f"{other}_{joint}"
            for side, other in (("left", "right"), ("right", "left"))
            for joint in ("hip", "knee", "ankle")}


def migrate_tables(frames, references):
    """Swap only MPI leg *names*; the static test is permutation invariant.

    Its max landmark displacement, max angular change and finite-angle count
    use both complete leg chains, so a simultaneous swap leaves them unchanged.
    Do not carry old image approvals forward.
    """
    for table in (frames, references):
        if "reference_mapping_revision" not in table or table.empty:
            raise ValueError("Missing nonempty revision-tagged 02 output")
        if not table.reference_mapping_revision.isin(
                [PREVIOUS_MAPPING_REVISION, REFERENCE_MAPPING_REVISION]).all():
            raise ValueError("Unsupported source mapping revision")
        if table.reference_mapping_revision.nunique() != 1:
            raise ValueError("Mixed revisions inside a source table")
    if not frames.split.isin(["train", "validation"]).all():
        raise ValueError("Fast migration is only allowed for the engineering pilot")
    if not frames.dataset.isin(["Fit3D", "MPI-INF-3DHP"]).all():
        raise ValueError("Unexpected dataset")
    if frames.duplicated(KEY).any() or references.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Duplicate reference/frame identity")
    if not references.merge(frames[KEY], on=KEY, how="left", indicator=True)._merge.eq("both").all():
        raise ValueError("Reference without matching frame")
    frames = frames.copy()
    references = references.copy()
    old = references.reference_mapping_revision.eq(PREVIOUS_MAPPING_REVISION)
    mpi_keys = frames.loc[frames.dataset.eq("MPI-INF-3DHP"), KEY]
    mpi_index = pd.MultiIndex.from_frame(mpi_keys)
    mask = old & pd.MultiIndex.from_frame(references[KEY]).isin(mpi_index)
    references.loc[mask, "landmark"] = references.loc[mask, "landmark"].replace(LEG_SWAP)
    if references.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Duplicate landmark after migration")
    frames["reference_mapping_revision"] = REFERENCE_MAPPING_REVISION
    references["reference_mapping_revision"] = REFERENCE_MAPPING_REVISION
    for field in ("reference_verified", "pose_label_verified", "view_verified",
                  "rgb_alignment_verified", "fit3d_overlay_verified",
                  "reference_eligible_pilot", "plane_valid", "bilateral_comparable"):
        if field in frames:
            frames[field] = False
    for field in ("pose_label", "view_label", "pose_label_source"):
        if field in frames:
            frames[field] = "unknown"
    for field in ("pose_label_evidence", "view_evidence", "alignment_evidence",
                  "fit3d_overlay_evidence"):
        if field in frames:
            frames[field] = ""
    if "view_deviation_deg" in frames:
        frames["view_deviation_deg"] = float("nan")
    return frames, references


def _atomic_csv(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            data.to_csv(f, index=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def refresh_pilot_references(env, *, target=150, reserve=50):
    """Reuse v1 static candidate CSVs, regenerate r3 evidence, no video scan.

    Both tables are backed up before either is replaced. Repeat after interruption
    is safe: only the old-revision reference table is relabelled.
    """
    from physioload_env import read_manifest, write_manifest
    if os.environ.get("PHYSIOLOAD_STUDY_MODE", "engineering_design") != "engineering_design":
        raise RuntimeError("Use full 02 for main study")
    frames_path = env.interim_dir / "static_frames.csv"
    references_path = env.interim_dir / "validated_reference_landmarks.csv"
    if not frames_path.is_file() or not references_path.is_file():
        raise FileNotFoundError("Existing 02 CSV files required")
    frames, references = pd.read_csv(frames_path), pd.read_csv(references_path)
    if (frames.get("reference_mapping_revision", pd.Series(dtype=str)).eq(REFERENCE_MAPPING_REVISION).all()
            and "reference_mapping_revision" in frames and "reference_mapping_revision" in references
            and references.reference_mapping_revision.eq(REFERENCE_MAPPING_REVISION).all()
            and (env.reference_review_dir / "frame_evidence_queue.csv").is_file()):
        # Reopening 02a must never reset newly reviewed records.
        return prepare_prevalidation(env, camera_map_path=None, pose_map_path=None,
                                     target=target, reserve=reserve)
    updated, mapped = migrate_tables(frames, references)
    old_protocol = read_manifest(env.interim_dir / ("static_protocol_" + PREVIOUS_MAPPING_REVISION))
    if not old_protocol or not old_protocol.get("params"):
        raise RuntimeError("Missing r2 static protocol; use full 02")
    params = old_protocol["params"]
    if params.get("confirmed_on_development"):
        raise RuntimeError("Confirmed development protocol requires full 02")
    # Check that raw references and RGB are available before changing outputs.
    from physioload.prevalidation import _balanced_queue
    limit = int(os.environ.get("PHYSIOLOAD_REVIEW_LIMIT", "300"))
    queue = _balanced_queue(updated, limit)
    missing = [str(p) for p in queue[["reference_path", "camera_path", "image_path"]].stack().unique()
               if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Ham v2 önbelleği eksik; 01 ile geri yükleyin: " + missing[0])
    backup = env.interim_dir / "_history" / "reference_mapping" / PREVIOUS_MAPPING_REVISION
    backup.mkdir(parents=True, exist_ok=True)
    for path, table in ((frames_path, frames), (references_path, references)):
        dest = backup / path.name
        if table.reference_mapping_revision.eq(PREVIOUS_MAPPING_REVISION).all():
            if dest.exists() and dest.read_bytes() != path.read_bytes():
                raise RuntimeError("Backup conflict: " + str(dest))
            if not dest.exists():
                shutil.copy2(path, dest)
    write_manifest(env.interim_dir / ("static_protocol_" + REFERENCE_MAPPING_REVISION),
                   params, version=env.processed_version, user=env.user, root=env.root)
    # The old protocol was only a fixed pilot; never promote it to a main lock.
    lock = {**params, "confirmed_on_development": False,
            "development_coverage": {"images": 0, "subjects": 0, "verified_poses": 0},
            "test_seen_during_selection": False, "selection_split": ["train", "validation"],
            "lock_status": "fixed_pilot"}
    write_manifest(env.calibrators_dir / ("static_protocol_lock_" + REFERENCE_MAPPING_REVISION),
                   lock, version=env.processed_version, user=env.user, root=env.root)
    _atomic_csv(references_path, mapped)
    _atomic_csv(frames_path, updated)
    # Preserve Fit3D images only when exact old template hashes match.
    # No previous reviewer decision is copied (including Fit3D).
    old_dir = env.reference_review_dir.parent / PREVIOUS_MAPPING_REVISION
    cameras = read_json(old_dir / "camera_view_map.template.json", {"views": {}})["views"]
    poses = read_json(old_dir / "pose_label_map.template.json", {"pose_labels": {}})["pose_labels"]
    dest_dir = env.reference_review_dir / "frame_evidence"
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in queue[queue.dataset.eq("Fit3D")].itertuples(index=False):
        key = f"{row.image_id}::{int(row.sample_frame)}"
        name = hashlib.sha256(key.encode()).hexdigest()[:24] + ".jpg"
        src, dst = old_dir / "frame_evidence" / name, dest_dir / name
        if src.is_file() and not dst.exists():
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            if cameras.get(key, {}).get("review_sha256") == poses.get(key, {}).get("review_sha256") == digest:
                shutil.copy2(src, dst)
                copied += 1
    result = prepare_prevalidation(env, camera_map_path=None, pose_map_path=None,
                                   target=target, reserve=reserve)
    atomic_json(env.reference_review_dir / "reference_migration_audit.json", {
        "from_revision": PREVIOUS_MAPPING_REVISION, "to_revision": REFERENCE_MAPPING_REVISION,
        "static_frames_reused": len(updated), "reference_rows": len(mapped),
        "fit3d_images_copied_hash_verified": copied,
        "old_approvals_carried": 0, "full_static_scan_repeated": False,
        "reason": "MPI anatomical leg-name permutation; static criteria invariant",
    })
    return result
