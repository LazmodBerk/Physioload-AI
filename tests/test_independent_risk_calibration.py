import numpy as np
import pandas as pd
import pytest

from physioload.risk_profiles import available_risk_profile, independent_view_risk, threshold_key
from physioload.validation_calibration import assert_subject_disjoint, calibrate_validation_risk


def test_unknown_b_and_reference_b_are_never_zero():
    assert np.isnan(independent_view_risk(0, "reference_3d_torso_pilot_only", "ref"))
    assert np.isnan(independent_view_risk(0, "unavailable", ""))
    assert np.isnan(independent_view_risk(10, "known_camera_plane", ""))
    assert independent_view_risk(45, "known_camera_plane", "independent measurement") == 0.5


def test_nested_profiles():
    assert available_risk_profile("mediapipe", "left_knee_angle", {"C","V","G","U"})["A3"] == ("C","V","G","U")
    assert available_risk_profile("rtmpose", "left_knee_angle", {"C","V","G","U"})["A3"] == ("C","G","U")
    assert available_risk_profile("rtmpose", "left_knee_angle", {"C","G"})["A3"] == ("C","G")
    assert "G" in available_risk_profile("rtmpose", "left_knee_angle", {"C","U"})["A3"]
    assert threshold_key("rtmpose","left_knee_angle","C|G") != threshold_key("rtmpose","left_knee_angle","C|G|U")


def fixture():
    return pd.DataFrame([dict(subject_id=p, split="validation", risk_A3=r, error=e)
                         for p in ("a","b","c") for r,e in ((0.1,1),(0.9,20))])


def test_validation_person_balanced():
    cut = calibrate_validation_risk(fixture())
    assert cut["origin"] == "validation_pilot"
    assert cut["risk_max"] == pytest.approx(0.1)
    assert cut["validation_coverage"] == pytest.approx(0.5)
    assert cut["validation_person_macro_mae"] == pytest.approx(1)


def test_insufficient_people_fixed():
    assert calibrate_validation_risk(fixture().query("subject_id != 'c'"))["origin"] == "fixed_pilot"


def test_test_data_rejected():
    rows = fixture()
    rows.loc[0,"split"] = "test"
    with pytest.raises(ValueError, match="validation-only"):
        calibrate_validation_risk(rows)
    with pytest.raises(ValueError, match="leakage"):
        assert_subject_disjoint(rows)
