"""Frozen feature sets. Missing secondary features never become zero risk."""

def risk_profile(backend, measurement):
    base = ("C",) if backend == "rtmpose" else ("C", "V")
    if measurement in {"external_force", "external_moment", "moment_arm", "external_force_n", "external_moment_nm", "moment_arm_m"}:
        return {"A0": ("C",), "A1": base, "A2": base + ("B", "G"), "A3": base + ("B", "G")}
    return {"A0": ("C",), "A1": base, "A2": base + ("B", "G"), "A3": base + ("B", "G", "U")}
