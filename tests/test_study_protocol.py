import numpy as np
import pandas as pd

from physioload.study_protocol import (
    assign_reference_geometry_groups,
    camera_view_label,
    development_coverage_lock,
)


def synthetic_frames(subjects=6, samples_per_subject=2):
    frames, refs = [], []
    triples = {
        "left": ("left_hip", "left_knee", "left_ankle"),
        "right": ("right_hip", "right_knee", "right_ankle"),
        "left_arm": ("left_shoulder", "left_elbow", "left_wrist"),
        "right_arm": ("right_shoulder", "right_elbow", "right_wrist"),
    }
    for subject in range(subjects):
        split = "train" if subject < 4 else "validation" if subject == 4 else "test"
        for sample in range(samples_per_subject):
            identity = {"image_id": f"s{subject}-{sample}", "sample_frame": sample}
            frames.append({**identity, "split": split, "subject_id": f"s{subject}", "pose_label": "unknown"})
            group = (subject + sample) % 3
            bend = (0.3, 0.8, 1.3)[group]
            points = {}
            for offset, names in enumerate(triples.values()):
                points[names[0]] = np.array([offset * 4.0, 0.0])
                points[names[1]] = np.array([offset * 4.0 + 1.0, 0.0])
                points[names[2]] = np.array([offset * 4.0 + 1.0 + np.cos(bend), np.sin(bend)])
            for name, point in points.items():
                refs.append({**identity, "landmark": name, "x": point[0], "y": point[1], "observed": True})
    return pd.DataFrame(frames), pd.DataFrame(refs)


def test_camera_id_is_a_view_label_without_orientation_claim():
    assert camera_view_label("Fit3D", "cam03") == "Fit3D::cam03"
    assert camera_view_label("Fit3D", "cam03", "front") == "front"


def test_pose_groups_are_fit_on_train_and_assigned_to_all_splits():
    frames, refs = synthetic_frames()
    labeled, protocol = assign_reference_geometry_groups(frames, refs)
    assert protocol["status"] == "fitted_on_train_reference_geometry"
    assert set(labeled.pose_label) == {"geometry_group_1", "geometry_group_2", "geometry_group_3"}
    assert labeled.pose_label_source.eq("train_reference_geometry").all()


def test_development_lock_never_counts_test_rows():
    frames, refs = synthetic_frames(subjects=7, samples_per_subject=8)
    labeled, _ = assign_reference_geometry_groups(frames, refs)
    lock = development_coverage_lock(labeled)
    assert not lock["confirmed_on_development"]
    assert lock["development_subjects"] == 0

    labeled["reference_verified"] = True
    labeled["pose_label_verified"] = True
    labeled["pose_label"] = [("standing", "bent", "raised_arms")[i % 3] for i in range(len(labeled))]
    lock = development_coverage_lock(labeled)
    assert lock["coverage_ready"]
    assert not lock["confirmed_on_development"]
    assert lock["development_subjects"] == 5
    approved = development_coverage_lock(labeled, approved_on_development=True, justification="development review")
    assert approved["confirmed_on_development"]
