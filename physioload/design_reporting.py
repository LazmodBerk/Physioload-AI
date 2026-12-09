"""First-semester descriptive evidence. No test fitting or invented measurements."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

DESIGN_REVISION = "design_closeout_v1"
DELTA_TOLERANCE = 1e-9
DATASETS = {"Fit3D", "MPI-INF-3DHP"}

def direction(delta, tolerance=DELTA_TOLERANCE):
    """A numerical tie is not an improvement; positive means higher error."""
    x = np.asarray(delta, dtype=float)
    return np.select([~np.isfinite(x), x < -tolerance, x > tolerance],
                     ["unavailable", "lower_error", "higher_error"], default="tie")

def compare_development_profiles(rows, fractions=(.25,.5,.75,1.0)):
    """Separate unit/indicator/profile/split; never compare different eligible pools."""
    from physioload.validation_calibration import assert_subject_disjoint
    assert_subject_disjoint(rows)
    stages = ("A0", "A1", "A2", "A3")
    cols = ["backend","split","measurement","unit","used_A3","dataset_scope",
            "target_coverage","coverage","n_pool","n_accepted","pool_subjects",
            "accepted_subjects","accepted_subject_ids","stage","mae","rmse","person_macro_mae",
            "accepted_severe"]
    if not set(rows.dataset.unique()) <= DATASETS:
        raise ValueError("Design dataset scope changed")
    if not rows.split.isin(["train","validation"]).all():
        raise ValueError("Design reporting cannot contain test rows")
    pool = rows.loc[rows.paired & rows.reference_verified & rows.physically_computable
                    & rows.sensitivity_in_A3.eq(True)
                    & rows[[f"risk_{s}" for s in stages]].notna().all(axis=1)
                    & rows.error.notna()].copy()
    pool["_key"] = pool.image_id.astype(str)+"::"+pool.sample_frame.astype(str)+"::"+pool.measurement
    groups = ["backend","split","measurement","unit","used_A3"]
    records = []
    for identity, group in pool.groupby(groups, sort=True, dropna=False):
        for source, part in [("all",group), *list(group.groupby("dataset",sort=True))]:
            for fraction in fractions:
                if not 0 < fraction <= 1:
                    raise ValueError("Invalid coverage fraction")
                k = min(len(part), max(1, int(np.ceil(fraction * len(part)))))
                for stage in stages:
                    kept = part.sort_values([f"risk_{stage}", "_key"],kind="stable").head(k)
                    error = kept.error.to_numpy(dtype=float)
                    records.append((*identity,source,fraction,k/len(part),len(part),k,
                      part.subject_id.nunique(),kept.subject_id.nunique(),
                      "|".join(sorted(kept.subject_id.astype(str).unique())),stage,
                      float(error.mean()),float(np.sqrt(np.mean(error**2))),
                      float(kept.groupby("subject_id").error.mean().mean()),
                      int(kept.severe.sum())))
    result = pd.DataFrame(records,columns=cols)
    index = groups+["dataset_scope","target_coverage"]
    base = result.loc[result.stage.eq("A0"),index+["mae","person_macro_mae","accepted_subjects"]]
    base = base.rename(columns={c:c+"_A0" for c in ("mae","person_macro_mae","accepted_subjects")})
    result = result.merge(base,on=index,how="left",validate="many_to_one")
    result["delta_mae"] = result.mae-result.mae_A0
    result["delta_person_macro_mae"] = result.person_macro_mae-result.person_macro_mae_A0
    result["delta_accepted_subjects"] = result.accepted_subjects-result.accepted_subjects_A0
    result["mae_direction"] = direction(result.delta_mae)
    result["macro_direction"] = direction(result.delta_person_macro_mae)
    return result

def sensitivity_summary(profile):
    """Aggregate perturbations with invalid denominator retained, not silently dropped."""
    keys = ["backend","split","dataset","pose_label","view_label","measurement","landmark","level","unit"]
    group = profile.groupby(keys,dropna=False)
    out = group.agg(attempts=("absolute_change","size"), valid=("absolute_change","count"),
        subjects=("subject_id","nunique"), mean_change=("absolute_change","mean"),
        median_change=("absolute_change","median"),
        p95_change=("absolute_change",lambda x:x.quantile(.95)),
        max_change=("absolute_change","max")).reset_index()
    out["invalid"] = out.attempts-out.valid
    out["invalid_fraction"] = out.invalid/out.attempts
    return out

def format_value(x, column=""):
    if pd.isna(x):
        return ""
    if isinstance(x,(float,np.floating)):
        if not np.isfinite(x): return ""
        col = column.lower()
        if "normalized" in col or "norm" in col or "level" in col: digits=6
        elif "risk" in col or "threshold" in col: digits=4
        elif "pct" in col or "percent" in col: digits=2
        else: digits=3
        # Preserve small nonzero values with scientific notation rather than misleading zero.
        if x and abs(x)<.5*10**(-digits): return f"{x:.3e}"
        return f"{x:.{digits}f}"
    return x

def formatted_table(table):
    return pd.DataFrame({c:table[c].map(lambda x:format_value(x,str(c))) for c in table.columns},
                        index=table.index)

def presentation_csv(table, path):
    formatted_table(table).to_csv(path,index=False)

def hash_files(paths):
    records=[]
    for path in sorted(set(map(Path,paths)),key=str):
        if not path.is_file(): continue
        digest=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
        records.append({"path":str(path),"bytes":path.stat().st_size,"sha256":digest.hexdigest()})
    return records

def camera_risk_controls():
    from physioload.risk_profiles import independent_view_risk
    cases=[
      ("aligned_known_plane",0,"known_camera_plane","controlled fixture",0.0),
      ("oblique_known_plane",45,"known_camera_plane","controlled fixture",0.5),
      ("perpendicular_known_plane",90,"known_camera_plane","controlled fixture",1.0),
      ("missing",None,"unavailable","",np.nan),
      ("reference_forbidden",45,"reference_3d_torso_pilot_only","reference",np.nan),
      ("missing_basis",45,"rgb_only_review","",np.nan),
      ("invalid_degree",-5,"known_camera_plane","controlled fixture",np.nan),
    ]
    records=[]
    for name,d,source,basis,expected in cases:
        actual=independent_view_risk(d,source,basis)
        records.append(dict(case=name,degree=d,source=source,expected=expected,actual=actual,
          passed=bool(np.isclose(actual,expected,equal_nan=True)),evidence="synthetic_unit_control_not_real_camera"))
    return pd.DataFrame(records)
