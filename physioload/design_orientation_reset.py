"""One-time reversible reset of extended-pilot orientation-dependent outputs."""
from pathlib import Path
import os
from physioload.design_extended import REVISION, is_extended
from physioload.reference_review import atomic_json

REVIEW_FILES = ("manual_review_journal.json","camera_view_map.reviewed.json","pose_label_map.reviewed.json",
                "independent_geometry_review.json","automatic_review_screen.json",
                "design_reference_proposals.csv","design_reference_proposals.sha256",
                "design_reference_vertical_calibration.json")
METRIC_FILES = ("automatic_review_audit_lock.json","automatic_review_audit.csv","automatic_review_screen.csv",
                "prevalidation_coverage.csv","prevalidation_candidates.csv","prevalidation_missing_evidence.csv",
                "prevalidation_projection_failures.csv","prevalidation_view_geometry_audit.csv",
                "extended_design_main_balance.csv","extended_design_reserve_balance.csv",
                "extended_design_reference_orientation.csv")
PROCESSED_FILES = ("prevalidation_selection.csv","prevalidation_reserve.csv",
                   "prevalidation_reference_landmarks.csv","prevalidation_reserve_reference_landmarks.csv")


def reset_orientation_once(env):
    if not is_extended(env.processed_version):
        raise ValueError("reset restricted to extended design")
    root = Path(env.reference_review_dir)
    archive = root / ("before_"+REVISION)
    marker = root / (REVISION+".reset.json")
    if marker.is_file():
        return archive
    # Move only named files in the current version, never raw data, templates,
    # JPEG evidence, queue, static scan or v1. Resume safely after interruption.
    for folder, names, scope in ((root,REVIEW_FILES,"review"),(env.metrics_dir,METRIC_FILES,"metrics"),
                                 (env.processed_dir,PROCESSED_FILES,"processed")):
        for name in names:
            src = Path(folder)/name
            dst = archive/scope/name
            if src.is_file():
                if dst.exists():
                    raise RuntimeError("Reset archive conflict: "+str(dst))
                dst.parent.mkdir(parents=True,exist_ok=True)
                os.replace(src,dst)
    atomic_json(marker,{"revision":REVISION,"archive":str(archive)})
    return archive
