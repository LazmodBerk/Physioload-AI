"""Frozen feature sets. Missing secondary features never become zero risk."""

def risk_profile(backend, measurement):
    base = ("C",) if backend == "rtmpose" else ("C", "V")
    if measurement in {"external_force", "external_moment", "moment_arm", "external_force_n", "external_moment_nm", "moment_arm_m"}:
        return {"A0": ("C",), "A1": base, "A2": base + ("B", "G"), "A3": base + ("B", "G")}
    return {"A0": ("C",), "A1": base, "A2": base + ("B", "G"), "A3": base + ("B", "G", "U")}


# Protocol revision: no reference-dependent features, explicit optional profiles.
RISK_PROTOCOL_REVISION = "rgb_independent_profiles_v2"
INDEPENDENT_VIEW_SOURCES = frozenset({"known_camera_plane", "rgb_only_review"})
MECHANICAL = frozenset({"external_force", "external_moment", "moment_arm",
                        "external_force_n", "external_moment_nm", "moment_arm_m"})


def available_risk_profile(backend, measurement, available):
    """Predefined nested profiles; missing secondary features are omitted, not zeroed.

    C and (for image geometry) G are mandatory; V only for MediaPipe, B and U
    optional. U-less A3 is descriptive, never a primary sensitivity comparison.
    Mechanical features unavailable in the current perturbation protocol are
    not imputed. A missing mandatory feature leaves that stage unavailable.
    """
    available = set(available)
    a0 = ("C",)
    a1 = a0 + (("V",) if backend == "mediapipe" and "V" in available else ())
    a2 = a1 + (("B",) if "B" in available else ())
    if measurement not in MECHANICAL:
        a2 += ("G",)
    a3 = a2 + (("U",) if measurement not in MECHANICAL and "U" in available else ())
    return {"A0": a0, "A1": a1, "A2": a2, "A3": a3}


def threshold_key(backend, measurement, used):
    return f"{backend}::{measurement}::{used or 'unavailable'}"


def independent_view_risk(degree, source, basis, full_risk=90.0):
    """Only explicit independent provenance; unknown and reference-derived -> NaN."""
    import math
    try:
        degree = float(degree)
        full_risk = float(full_risk)
    except (TypeError, ValueError):
        return float("nan")
    if (source not in INDEPENDENT_VIEW_SOURCES or not isinstance(basis, str)
            or not basis.strip() or not math.isfinite(degree) or not 0 <= degree <= 180
            or not math.isfinite(full_risk) or full_risk <= 0):
        return float("nan")
    return min(1.0, degree / full_risk)
