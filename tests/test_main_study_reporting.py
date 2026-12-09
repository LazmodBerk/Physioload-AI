"""Regression checks for main-study guards; no real measurements are invented."""
import numpy as np
import pandas as pd
import pytest

from physioload.main_study import main_coverage
from physioload.reporting_audit import change_label, compare_measurement_profiles, publication_value
from physioload.validation_calibration import assert_subject_disjoint


def sample_rows():
    rows = []
    for i in range(1000):
        person = i % 12
        split = "train" if person < 6 else "validation" if person < 9 else "test"
        dataset = "Fit3D" if person % 2 else "MPI-INF-3DHP"
        rows.append(dict(image_id=f"frame_{i}", sample_frame=0, dataset=dataset,
            subject_id=f"{dataset}::{person}", split=split,
            pose_label=("standing","seated","arms_raised")[(i // 12) % 3],
            view_label=("front","side")[(i // 12) % 2],
            bilateral_comparable=False, view_deviation_deg=np.nan))
    return pd.DataFrame(rows)


def test_main_coverage_requires_real_held_out_people():
    rows = sample_rows()
    assert bool(main_coverage(rows).target_met.iloc[0])
    assert not bool(main_coverage(rows.iloc[:999]).target_met.iloc[0])
    assert not bool(main_coverage(rows[rows.split.ne("test")]).target_met.iloc[0])


def test_no_subject_leakage():
    rows = sample_rows()
    rows.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        assert_subject_disjoint(rows)


def test_neutral_outcome_and_precision():
    assert change_label(-8.8e-16) == "equal"
    assert change_label(-0.01) == "lower_error"
    assert change_label(0.01) == "higher_error"
    assert publication_value(1.23456) == "1.235"
    assert "e" in publication_value(0.000001)


def test_secondary_comparison_reports_worse_outcome_without_hiding_it():
    rows = pd.DataFrame(dict(
        image_id=["a","b"], sample_frame=[0,0], backend=["mediapipe"]*2,
        measurement=["left_knee_angle"]*2, unit=["degree"]*2,
        used_A3=["C|G|U"]*2, subject_id=["s1","s2"],
        error=[1.,9.], paired=[True]*2, reference_verified=[True]*2,
        physically_computable=[True]*2, sensitivity_in_A3=[True]*2,
        risk_A0=[0.,1.], risk_A1=[0.,1.], risk_A2=[0.,1.], risk_A3=[1.,0.]))
    report = compare_measurement_profiles(rows,[.5,1.])
    assert report.loc[report.stage.eq("A3") & report.target_coverage.eq(.5),"mae_outcome"].iloc[0] == "higher_error"
    assert report.loc[report.stage.eq("A3") & report.target_coverage.eq(1.),"mae_outcome"].iloc[0] == "equal"
