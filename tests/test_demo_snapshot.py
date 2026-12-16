"""Regression checks for the exact extended-design demo threshold snapshot."""
import json
import math
from pathlib import Path
from demo.measurement_core import DEFS, PILOT_ID

def test_extended_demo_threshold_snapshot():
    snapshot = json.loads((Path(__file__).resolve().parents[1] /
                           "demo/pilot_thresholds.json").read_text())
    assert snapshot["experiment"] == PILOT_ID == "engineering_prevalidation_da9b41bb475921df"
    assert snapshot["source_commit"] == "50bf63d"
    assert snapshot["source_manifest_sha256"] == "52b0f8f9aa5b4380d7e83b2d5acf0d9fb3db851e4a65542653d11d8630c406a3"
    assert snapshot["source"] == "calibrators/design_final/four_model_pilot/threshold_lock/manifest.json"
    assert snapshot["confirmed_on_development"] is False
    thresholds = snapshot["thresholds"]
    assert set(thresholds) == {f"mediapipe::{name}::{profile}" for name in DEFS
                               for profile in ("C|V|G|U", "C|G|U")}
    expected = {"left_knee_angle":0.08873498063694205,"right_knee_angle":0.10176417691277942,"left_elbow_angle":0.1203978105274985,"right_elbow_angle":0.21296432043416372,"trunk_orientation":0.012459177602591739,"left_shank_orientation":0.15228077668201354,"knee_bilateral_asymmetry":0.5,"com_projection_x":0.5,"com_projection_y":0.5}
    for name, value in expected.items():
        cut = thresholds[f"mediapipe::{name}::C|V|G|U"]
        assert math.isclose(cut["risk_max"], value, rel_tol=0, abs_tol=0)
        assert cut["origin"] == ("fixed_pilot" if value == .5 else "validation_pilot")
        assert thresholds[f"mediapipe::{name}::C|G|U"] == {
            "risk_max": .5, "origin": "fixed_pilot"}
