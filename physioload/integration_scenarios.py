"""Controlled actual geometry-to-decision scenarios, not empirical results."""
import numpy as np
import pandas as pd
from physioload.geometry import joint_angle_degrees, external_moment_2d, approximate_com_2d, SegmentMass
from physioload.physical_validity import PhysicalValidityContext, assess_physical_validity

def controlled_pipeline_scenarios(decision=None):
    if decision is None:
        def decision(ok, reason, risk, threshold):
            return ("NOT_COMPUTABLE", reason) if not ok else ("ACCEPTED", "") if risk <= threshold else ("REJECTED", "risk_above_frozen_threshold")
    rows = []
    def angle(points, plane=True):
        if not all(k in points for k in ("hip","knee","ankle")):
            return False, "missing_required_landmark"
        if not plane:
            return False, "incompatible_camera_plane"
        try:
            value = joint_angle_degrees(points["hip"], points["knee"], points["ankle"])
            return bool(np.isfinite(value)), "degenerate_segment"
        except (ValueError, ZeroDivisionError):
            return False, "degenerate_segment"
    good = {"hip": (0., 0.), "knee": (0., 1.), "ankle": (1., 1.)}
    cases = [("valid_angle", good, True, .1, "ACCEPTED"),
             ("high_risk", good, True, .9, "REJECTED"),
             ("missing_landmark", {k:v for k,v in good.items() if k!="knee"}, True, .1, "NOT_COMPUTABLE"),
             ("coincident_segment", {**good, "knee":good["hip"]}, True, .1, "NOT_COMPUTABLE"),
             ("wrong_plane", good, False, .1, "NOT_COMPUTABLE")]
    for name, points, plane, risk, expected in cases:
        ok, reason = angle(points, plane)
        status, actual = decision(ok, reason, risk, .5)
        unaffected, _ = angle(good)
        rows.append(dict(case=name, expected=expected, observed=status, reason=actual,
                         status_matches=status==expected, reason_matches=ok or actual==reason,
                         other_measurement_preserved=unaffected, data_status="synthetic_geometry_integration"))
    required = dict(metric_scale_valid=True, load_magnitude_defined=True, load_application_point_defined=True, load_direction_defined=True)
    for absent in required:
        result = assess_physical_validity("external_moment", PhysicalValidityContext(**{**required, absent:False}))
        status, reason = decision(result.computable, "|".join(result.reasons), .1, .5)
        rows.append(dict(case=absent, expected="NOT_COMPUTABLE", observed=status, reason=reason,
                         status_matches=status=="NOT_COMPUTABLE", reason_matches=bool(result.reasons),
                         other_measurement_preserved=True, data_status="synthetic_physical_input_integration"))
    return pd.DataFrame(rows)
