"""Publication tables are rounded only for display; raw CSVs remain full precision."""
from __future__ import annotations
import numpy as np
import pandas as pd

ATOL = 1e-9


def change_label(delta, atol=ATOL):
    if not np.isfinite(delta):
        return "unavailable"
    if abs(delta) <= atol:
        return "equal"
    return "lower_error" if delta < 0 else "higher_error"


def publication_value(value):
    # Three decimals for ordinary quantities; retain meaningful small values.
    if not np.isfinite(value):
        return "NA"
    if value and abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:.3f}"


def compare_measurement_profiles(rows, fractions):
    """Secondary experiments, never pool degree and pixel errors together."""
    result = []
    eligible = rows.loc[rows.paired & rows.reference_verified & rows.physically_computable
                        & rows.sensitivity_in_A3.eq(True)
                        & rows[["risk_A0","risk_A1","risk_A2","risk_A3"]].notna().all(axis=1)].copy()
    eligible["stable_key"] = eligible.image_id.astype(str) + "::" + eligible.sample_frame.astype(str)
    for (backend, measurement, unit, profile), group in eligible.groupby(
            ["backend","measurement","unit","used_A3"], dropna=False):
        for fraction in fractions:
            k = min(len(group), max(1, int(np.ceil(fraction * len(group)))))
            baseline = group.sort_values(["risk_A0","stable_key"],kind="stable").head(k)
            for stage in ("A0","A1","A2","A3"):
                kept = group.sort_values([f"risk_{stage}","stable_key"],kind="stable").head(k)
                mae = kept.error.mean()
                macro = kept.groupby("subject_id").error.mean().mean()
                base = baseline.error.mean()
                base_macro = baseline.groupby("subject_id").error.mean().mean()
                result.append(dict(backend=backend,measurement=measurement,unit=unit,
                    profile=profile,stage=stage,target_coverage=fraction,n_pool=len(group),
                    accepted=k,coverage=k/len(group),pool_subjects=group.subject_id.nunique(),
                    accepted_subjects=kept.subject_id.nunique(),mae=mae,
                    rmse=np.sqrt(np.mean(kept.error**2)),person_macro_mae=macro,
                    mae_delta_vs_A0=mae-base,macro_delta_vs_A0=macro-base_macro,
                    mae_outcome=change_label(mae-base),macro_outcome=change_label(macro-base_macro)))
    return pd.DataFrame(result, columns=["backend","measurement","unit","profile","stage",
        "target_coverage","n_pool","accepted","coverage","pool_subjects","accepted_subjects",
        "mae","rmse","person_macro_mae","mae_delta_vs_A0","macro_delta_vs_A0","mae_outcome","macro_outcome"])


def write_publication_table(table, path):
    formatted = table.copy()
    for column in formatted.select_dtypes(include=["floating"]).columns:
        formatted[column] = formatted[column].map(publication_value)
    formatted.to_csv(path, index=False)
