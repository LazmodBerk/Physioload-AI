import numpy as np
import pandas as pd
import pytest

from physioload.design_reporting import (
    camera_risk_controls, compare_development_profiles, direction,
    format_value, sensitivity_summary,
)


def examples():
    rows=[]
    for subject, error, risk0, risk3 in [("p1",2,.9,.1),("p2",8,.1,.9)]:
        for name in ("left_knee_angle","trunk_orientation","knee_bilateral_asymmetry"):
            rows.append(dict(backend="mediapipe",split="validation",measurement=name,
                unit="degree",used_A3="C|V|G|U",dataset="Fit3D",image_id=subject,
                sample_frame=0,subject_id=subject,paired=True,reference_verified=True,
                physically_computable=True,sensitivity_in_A3=True,error=error,severe=False,
                risk_A0=risk0,risk_A1=risk0,risk_A2=risk3,risk_A3=risk3))
    return pd.DataFrame(rows)


def test_equal_coverage_per_measurement_and_full_tie():
    result=compare_development_profiles(examples(),(.5,1))
    a3=result.loc[result.stage.eq("A3") & result.dataset_scope.eq("all")]
    assert a3.measurement.nunique()==3
    assert a3.loc[a3.target_coverage.eq(.5),"mae_direction"].eq("lower_error").all()
    assert a3.loc[a3.target_coverage.eq(1),"mae_direction"].eq("tie").all()
    assert a3.loc[a3.target_coverage.eq(.5),"n_accepted"].eq(1).all()


def test_design_rejects_test_split():
    rows=examples().assign(split="test")
    with pytest.raises(ValueError,match="test rows"):
        compare_development_profiles(rows)


def test_missing_features_not_admitted_and_empty_result():
    rows=examples().assign(sensitivity_in_A3=False)
    assert compare_development_profiles(rows).empty


def test_numerical_direction_and_presentation():
    assert direction([1e-16,-1e-16,-1,1,np.nan]).tolist()==[
        "tie","tie","lower_error","higher_error","unavailable"]
    assert format_value(1.234567,"mae")=="1.235"
    assert format_value(.0123456,"risk_A3")=="0.0123"
    assert format_value(.0000012,"normalized_error")=="0.000001"


def test_failed_perturbation_denominator():
    rows=pd.DataFrame([dict(backend="reference",split="train",dataset="Fit3D",
        pose_label="standing",view_label="front",measurement="left_knee_angle",
        landmark="left_knee",level=.002,unit="degree",subject_id="p1",
        absolute_change=change) for change in [1.,2.,np.nan]])
    out=sensitivity_summary(rows).iloc[0]
    assert out.attempts==3 and out.valid==2 and out.invalid==1
    assert out.invalid_fraction==pytest.approx(1/3)


def test_camera_controls_are_synthetic_and_pass():
    table=camera_risk_controls()
    assert table.passed.all()
    assert table.evidence.eq("synthetic_unit_control_not_real_camera").all()
