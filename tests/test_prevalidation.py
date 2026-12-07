import hashlib
import pandas as pd

from physioload.prevalidation import apply_validation_evidence, balanced_prevalidation_subset


def make_frames(count=180):
    rows = []
    for index in range(count):
        rows.append({
            "image_id": f"image-{index}", "sample_frame": index,
            "dataset": "Fit3D" if index % 2 else "MPI-INF-3DHP",
            "subject_id": f"person-{index % 6}", "trial_id": f"trial-{index}",
            "camera_id": f"cam-{index % 2}", "split": "train" if index % 3 else "validation",
            "rgb_readable": True,
        })
    return pd.DataFrame(rows)


def evidence_maps(frames, tmp_path):
    cameras, poses = {}, {}
    pose_labels = ("neutral", "squat", "reach")
    view_labels = ("frontal", "sagittal")
    for index, row in frames.iterrows():
        key = f"{row.image_id}::{row.sample_frame}"
        path = tmp_path / (hashlib.sha256(key.encode()).hexdigest()[:24]+".jpg")
        path.write_bytes(b"synthetic test fixture")
        scope = {"review_path":str(path),"review_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"reviewer":"synthetic test","method":"unit test"}
        cameras[key] = {
            **scope, "plane_valid": True, "deviation_deg": 0,
            "label": view_labels[index % 2], "view_verified": True, "view_evidence": f"review-{index}",
            "rgb_alignment_verified": True, "alignment_evidence": f"alignment-{index}",
            "fit3d_overlay_verified": True, "fit3d_overlay_evidence": f"overlay-{index}",
        }
        poses[f"{row.image_id}::{row.sample_frame}"] = {
            **scope,
            "label": pose_labels[index % 3], "verified": True, "evidence": f"pose-review-{index}",
        }
    return cameras, poses


def test_evidence_requires_nonempty_independent_records():
    frames = make_frames(1)
    camera_key = "MPI-INF-3DHP::person-0::trial-0::cam-0"
    pose_key = "image-0::0"
    result = apply_validation_evidence(
        frames,
        {camera_key: {"label": "frontal", "view_verified": True, "rgb_alignment_verified": True}},
        {pose_key: {"label": "neutral", "verified": True}},
    )
    assert not result.loc[0, "reference_verified"]
    assert not result.loc[0, "view_verified"]
    assert not result.loc[0, "pose_label_verified"]


def test_balanced_subset_is_deterministic_and_meets_engineering_target(tmp_path):
    frames = make_frames()
    cameras, poses = evidence_maps(frames, tmp_path)
    verified = apply_validation_evidence(frames, cameras, poses)
    references = verified[["image_id", "sample_frame"]]
    first, coverage, missing = balanced_prevalidation_subset(verified, references, target=150)
    second, second_coverage, _ = balanced_prevalidation_subset(verified, references, target=150)
    assert first[["image_id", "sample_frame"]].equals(second[["image_id", "sample_frame"]])
    assert coverage == second_coverage
    assert coverage["target_met"]
    assert coverage["subjects"] >= 5
    assert coverage["verified_poses"] >= 3
    assert coverage["verified_views"] >= 2
    assert not first["split"].eq("test").any()
    assert missing.empty


def test_test_rows_and_missing_reference_evidence_are_excluded(tmp_path):
    frames = make_frames(10)
    frames.loc[0, "split"] = "test"
    cameras, poses = evidence_maps(frames, tmp_path)
    verified = apply_validation_evidence(frames, cameras, poses)
    selected, coverage, missing = balanced_prevalidation_subset(
        verified, verified.iloc[2:][["image_id", "sample_frame"]], target=10,
    )
    assert not selected["split"].eq("test").any()
    assert not coverage["target_met"]
    assert "reference_landmarks" in set(missing["missing_reason"])


def test_evidence_is_frame_scoped_and_hash_checked(tmp_path):
    frames = make_frames(2)
    cameras, poses = evidence_maps(frames, tmp_path)
    key = "image-0::0"
    cameras[key]["review_sha256"] = "bad"
    result = apply_validation_evidence(frames, cameras, poses)
    assert not result.loc[0,"reference_verified"]
    assert result.loc[1,"reference_verified"]
    cameras = {"MPI-INF-3DHP::cam-0":cameras[key]}
    assert not apply_validation_evidence(frames,cameras,poses).reference_verified.any()
