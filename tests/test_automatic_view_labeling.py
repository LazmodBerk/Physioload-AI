import numpy as np

from physioload.automatic_view_labeling import (
    AutomaticLabelConfig, alignment_metrics, label_one, view_bin_deviation,
)
from physioload.auto_main_selection import classify_bearing


def test_requested_five_view_boundaries_and_deviation():
    assert classify_bearing(0) == "front"
    assert classify_bearing(22.5) == "front_oblique"
    assert classify_bearing(67.5) == "side"
    assert classify_bearing(112.5) == "back_oblique"
    assert classify_bearing(157.5) == "back"
    assert classify_bearing(180) == "back"
    assert view_bin_deviation(52.0, "front_oblique") == 7.0


def test_alignment_metrics_uses_normalized_rmse_and_confidence():
    reference = np.arange(34, dtype=float).reshape(17, 2) + 20
    prediction = reference.copy()
    observed = np.ones(17, dtype=bool)
    confidence = np.full(17, .9)
    result = alignment_metrics(prediction, confidence, reference, observed, 640, 480)
    assert result["automatic_rgb_reference_consistent"]
    assert result["automatic_alignment_rmse_norm"] == 0
    bad = alignment_metrics(prediction + 200, confidence, reference, observed, 640, 480)
    assert not bad["automatic_rgb_reference_consistent"]


def test_alignment_metrics_does_not_accept_missing_critical_landmarks():
    config = AutomaticLabelConfig(minimum_common_landmarks=8)
    xy = np.zeros((17, 2), dtype=float)
    observed = np.zeros(17, dtype=bool)
    observed[:3] = True
    result = alignment_metrics(xy, np.ones(17), xy, observed, 100, 100, config)
    assert not result["automatic_rgb_reference_consistent"]
    assert result["automatic_common_landmarks"] < 8


def test_label_one_records_pose_detection_failure(monkeypatch):
    class MissingPose:
        def predict(self, _rgb):
            raise RuntimeError("MediaPipe did not detect a pose")

    row = type("Row", (), {
        "image_id": "fit3d-s1-c1-f1", "sample_frame": 1,
    })()
    monkeypatch.setattr(
        "physioload.automatic_view_labeling.reference_metadata",
        lambda _row: {
            "auto_view": "front", "auto_pose": "standing", "auto_reason": "",
            "reference_torso_bearing_deg": 10.0,
            "reference_frontal_plane_deviation_deg": 10.0,
        },
    )
    monkeypatch.setattr(
        "physioload.automatic_view_labeling._read_rgb",
        lambda _row: np.zeros((32, 32, 3), dtype=np.uint8),
    )
    result = label_one(row, MissingPose())
    assert result["automatic_label_status"] == "failed"
    assert result["automatic_failure_reason"] == "MediaPipe did not detect a pose"
