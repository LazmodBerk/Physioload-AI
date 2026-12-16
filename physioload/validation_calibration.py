"""Person-disjoint, profile-specific validation threshold selection."""
from __future__ import annotations
import numpy as np
import pandas as pd


def assert_subject_disjoint(rows):
    if rows[["subject_id", "split"]].isna().any().any():
        raise ValueError("Missing person or partition")
    # Project subject IDs are globally qualified; check those identities directly.
    if rows.groupby("subject_id").split.nunique().gt(1).any():
        raise ValueError("Subject leakage across data splits")


def calibrate_validation_risk(rows, *, fixed_risk=0.5, minimum_subjects=3,
                              minimum_coverage=0.5, severe_degree=10.0):
    """Minimize person-macro accepted MAE, subject to per-person coverage.

    Input must be validation only. The selected threshold is exploratory until
    the development protocol is explicitly approved. No test rows are accepted.
    """
    if not rows.split.eq("validation").all():
        raise ValueError("Threshold fitting requires validation-only rows")
    if minimum_subjects < 3 or not 0 < minimum_coverage <= 1 or not 0 <= fixed_risk <= 1:
        raise ValueError("Invalid calibration protocol")
    held = rows.copy()
    finite = (np.isfinite(held.risk_A3) & np.isfinite(held.error)
              & held.risk_A3.between(0, 1) & held.error.ge(0))
    held = held.loc[finite]
    people = int(held.subject_id.nunique())
    severe = held.error.gt(severe_degree)
    result = dict(risk_max=float(fixed_risk), origin="fixed_pilot",
                  validation_subjects=people, validation_measurements=int(len(held)),
                  severe_subjects=int(held.loc[severe, "subject_id"].nunique()),
                  nonsevere_subjects=int(held.loc[~severe, "subject_id"].nunique()),
                  validation_coverage=None, validation_person_macro_mae=None,
                  objective="minimum person-macro MAE at minimum per-person coverage",
                  reason="insufficient_validation_people_or_risk_variation")
    if people < minimum_subjects or held.risk_A3.nunique() < 2:
        return result
    sizes = held.groupby("subject_id").size()
    choices = []
    for threshold in sorted(set(held.risk_A3.tolist()) | {1.0}):
        kept = held.loc[held.risk_A3.le(threshold)]
        counts = kept.groupby("subject_id").size().reindex(sizes.index, fill_value=0)
        if (counts / sizes < minimum_coverage).any():
            continue
        macro = float(kept.groupby("subject_id").error.mean().mean())
        coverage = float(len(kept) / len(held))
        choices.append((macro, -coverage, float(threshold)))
    if not choices:
        result["reason"] = "no_feasible_validation_threshold"
        return result
    macro, negative_coverage, threshold = min(choices)
    result.update(risk_max=threshold, origin="validation_pilot",
                  validation_coverage=-negative_coverage,
                  validation_person_macro_mae=macro, reason="validation_mae_optimized")
    return result
