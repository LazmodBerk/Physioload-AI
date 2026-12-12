"""Minimal single-frame engineering-design demonstrator (not a clinical tool).

Run from the repository root: python -m streamlit run demo/app.py
Pure geometry smoke test: python demo/app.py --self-test
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from threading import Lock

import numpy as np

# Allow running directly without modifying the installed physioload package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physioload.geometry import joint_angle_degrees
from physioload.landmarks import map_to_common
from physioload.risk_profiles import available_risk_profile, threshold_key
from physioload.pose import MediaPipePoseEstimator


ANGLES = {
    "left_knee_angle": ("Sol diz", ("left_hip", "left_knee", "left_ankle")),
    "right_knee_angle": ("Sağ diz", ("right_hip", "right_knee", "right_ankle")),
    "left_elbow_angle": ("Sol dirsek", ("left_shoulder", "left_elbow", "left_wrist")),
    "right_elbow_angle": ("Sağ dirsek", ("right_shoulder", "right_elbow", "right_wrist")),
}
# Exact values from the final two-model pilot validation_profile_thresholds.csv,
# engineering_prevalidation_30682ec36a02a51f; not approved/frozen main-study thresholds.
VALIDATION_THRESHOLDS = {
    "left_knee_angle": 0.236379927485195,
    "right_knee_angle": 0.197975438319007,
    "left_elbow_angle": 0.1057110735061179,
    "right_elbow_angle": 0.1950561397376009,
}
FIXED_PILOT_THRESHOLD = 0.50
PILOT_ID = "engineering_prevalidation_30682ec36a02a51f"
REASONS = {
    "missing_required_landmark": "Gerekli nokta eksik veya görüntü dışında.",
    "degenerate_segment": "Segment çok kısa veya çakışık.",
    "unstable_perturbed_geometry": "Nokta bozunumunda geometri kararsız.",
    "model_risk_unavailable": "Zorunlu risk girdisi yok.",
    "invalid_frozen_threshold": "Uygun pilot eşik yok.",
    "risk_above_frozen_threshold": "Risk pilot eşiğini aşıyor.",
    "required_inputs_present_and_risk_within_threshold": "Risk pilot eşik içinde.",
    "no_pose": "Kişi algılanamadı.",
}
STATUS = {"ACCEPTED": "KABUL", "REJECTED": "RET", "NOT_COMPUTABLE": "HESAPLANAMAZ"}


@dataclass(frozen=True)
class Decision:
    name: str
    status: str
    reason: str
    reported_value: float | None = None
    risk: float | None = None
    threshold: float | None = None
    profile: str = ""


def angle_geometry(points: np.ndarray, diagonal: float) -> tuple[float, float]:
    """04 notebook: projected interior angle and geometry conditioning."""
    lengths = np.linalg.norm(points[[0, 2]] - points[1], axis=1)
    if not np.isfinite(points).all() or min(lengths) < 0.002 * diagonal:
        raise ValueError("degenerate_segment")
    short, long = sorted(lengths)
    geometry = max(min(1.0, 0.002 * diagonal / short), 1.0 - short / long)
    return joint_angle_degrees(*points), float(geometry)


def score_risk(values: np.ndarray) -> float:
    """Missing scores are unknown rather than zero risk."""
    return float(1.0 - np.clip(np.min(values), 0, 1)) if np.isfinite(values).all() else np.nan


def decide_angle(name, points, confidence, visibility, diagonal) -> Decision:
    """04–07 pilot rules for one projected angle; no references or new calibration."""
    if points is None:
        return Decision(name, "NOT_COMPUTABLE", "missing_required_landmark")
    try:
        value, geometry = angle_geometry(points, diagonal)
    except ValueError:
        return Decision(name, "NOT_COMPUTABLE", "degenerate_segment")

    # 05: 3 levels x 3 critical points x 2 axes x 2 directions = 36.
    # Any invalid perturbation makes the angle physically non-computable.
    middle = []
    for level in (0.001, 0.002, 0.004):
        for i in range(3):
            for axis in range(2):
                for sign in (-1, 1):
                    perturbed = points.copy()
                    perturbed[i, axis] += sign * level * diagonal
                    try:
                        angle, _ = angle_geometry(perturbed, diagonal)
                    except ValueError:
                        return Decision(name, "NOT_COMPUTABLE", "unstable_perturbed_geometry")
                    if level == 0.002:
                        middle.append(abs(angle - value))
    risks = {
        "C": score_risk(confidence), "V": score_risk(visibility),
        "G": geometry, "U": min(1.0, max(middle) / 30.0),
    }
    # No independent camera plane metadata for arbitrary captured frames: B absent.
    present = {key for key, val in risks.items() if np.isfinite(val)}
    used = available_risk_profile("mediapipe", name, present)["A3"]
    if not set(used) <= present:
        return Decision(name, "REJECTED", "model_risk_unavailable")
    profile = "|".join(used)
    key = threshold_key("mediapipe", name, profile)
    if key == f"mediapipe::{name}::C|V|G|U":
        threshold = VALIDATION_THRESHOLDS[name]
    elif key == f"mediapipe::{name}::C|G|U":
        # This reduced profile is fixed_pilot in the same threshold archive.
        threshold = FIXED_PILOT_THRESHOLD
    else:
        return Decision(name, "REJECTED", "invalid_frozen_threshold", profile=profile)
    risk = float(np.mean([risks[k] for k in used]))
    if risk > threshold:
        return Decision(name, "REJECTED", "risk_above_frozen_threshold",
                        risk=risk, threshold=threshold, profile=profile)
    return Decision(name, "ACCEPTED", "required_inputs_present_and_risk_within_threshold",
                    reported_value=value, risk=risk, threshold=threshold, profile=profile)


def analyze_pose(pose, width, height):
    """Adapter from existing MediaPipe result to four measurement-level decisions."""
    common = map_to_common(pose.keypoints_xy, pose.confidence, backend="mediapipe")
    vis = (map_to_common(pose.keypoints_xy, pose.visibility, backend="mediapipe").confidence
           if pose.visibility is not None else np.full(len(common.names), np.nan))
    observed = (common.observed & np.isfinite(common.xy).all(axis=1)
                & (common.xy[:, 0] >= 0) & (common.xy[:, 0] < width)
                & (common.xy[:, 1] >= 0) & (common.xy[:, 1] < height))
    indices = {name: i for i, name in enumerate(common.names)}
    decisions = []
    for name, (_, triple) in ANGLES.items():
        ids = [indices[joint] for joint in triple]
        points = common.xy[ids].copy() if observed[ids].all() else None
        decisions.append(decide_angle(name, points, common.confidence[ids],
                                      vis[ids], np.hypot(width, height)))
    return decisions, common, observed


def overlay(image, common, observed):
    """Draw predicted skeleton only, never label a rejected angle with its value."""
    from PIL import ImageDraw
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    idx = {n: i for i, n in enumerate(common.names)}
    connections = {
        ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
        ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    }
    for _, triple in ANGLES.values():
        connections.update(zip(triple[:-1], triple[1:]))
    width = max(2, round(image.width / 280))
    def point(i):
        return tuple(int(round(v)) for v in common.xy[i])
    for a, b in sorted(connections):
        i, j = idx[a], idx[b]
        if observed[i] and observed[j]:
            draw.line([point(i), point(j)], fill="#326F59", width=width)
    for name in {joint for _, triple in ANGLES.values() for joint in triple}:
        i = idx[name]
        if observed[i]:
            x, y = point(i)
            r = max(3, width + 1)
            draw.ellipse((x-r, y-r, x+r, y+r), fill="white", outline="#203E35", width=width)
    return annotated


def self_test():
    """No camera, model download, or raw datasets required."""
    name = "left_knee_angle"
    p = np.array([[50., 20.], [50., 50.], [80., 50.]])
    good = np.ones(3)
    bad = np.zeros(3)
    d = decide_angle(name, p, good, good, 100.)
    assert d.status == "ACCEPTED" and abs(d.reported_value - 90) < 1e-8
    assert d.threshold == VALIDATION_THRESHOLDS[name]
    d = decide_angle(name, p, bad, bad, 100.)
    assert d.status == "REJECTED" and d.reported_value is None
    d = decide_angle(name, None, good, good, 100.)
    assert d.status == "NOT_COMPUTABLE" and d.reported_value is None
    d = decide_angle(name, np.zeros((3, 2)), good, good, 100.)
    assert d.reason == "degenerate_segment" and d.reported_value is None
    d = decide_angle(name, p, np.full(3, np.nan), good, 100.)
    assert d.reason == "model_risk_unavailable" and d.reported_value is None
    d = decide_angle(name, p, good, np.full(3, np.nan), 100.)
    assert d.profile == "C|G|U" and d.threshold == FIXED_PILOT_THRESHOLD
    unstable = np.array([[50., 50.], [50.3, 50.], [80., 50.]])
    d = decide_angle(name, unstable, good, good, 100.)
    assert d.reason == "unstable_perturbed_geometry" and d.reported_value is None
    print("PASS: 7 deterministic demo geometry/decision scenarios")


def main():
    import streamlit as st
    from PIL import Image, ImageOps, UnidentifiedImageError

    st.set_page_config(page_title="PhysioLoad AI | Tasarım demosu", layout="wide")
    st.title("PhysioLoad AI")
    st.caption("Mühendislik tasarımı · Tek kare · MediaPipe Pose Heavy · 2B açı göstergeleri")
    st.info("Ön doğrulama prototipi. Tam vücudu kameraya al, sabit dur ve bir kare yakala. "
            "Klinik değerlendirme değildir; bağımsız kamera düzlemi doğrulanmış değildir.")

    @st.cache_resource
    def model():
        return MediaPipePoseEstimator(), Lock()

    with st.sidebar:
        st.header("Deney kapsamı")
        st.write("4 temel açı • A3 pilot risk • üç durumlu karar")
        st.caption("Eşik kaynağı: " + PILOT_ID)
        st.caption("B kamera riski mevcut değil; sıfır kabul edilmez. "
                   "Eşikler danışman onaylı nihai eşikler değildir.")
        if st.button("Modeli hazırla"):
            try:
                with st.spinner("MediaPipe modeli hazırlanıyor…"):
                    model()
                st.success("Model hazır.")
            except Exception as exc:
                st.error("Model yüklenemedi: " + str(exc))
        st.caption("İlk model indirmesi internet gerektirebilir. Görüntü ve sonuç diske yazılmaz.")

    col_input, col_result = st.columns([1, 1.15])
    with col_input:
        mode = st.radio("Görüntü kaynağı", ["Kamera", "Tek fotoğraf (yedek)"], horizontal=True)
        captured = (st.camera_input("Kameradan kare yakala") if mode == "Kamera"
                    else st.file_uploader("JPG veya PNG", type=["jpg", "jpeg", "png"]))
    if captured is None:
        st.session_state.pop("demo_result", None)
        with col_result:
            st.write("Bir kare yakaladığında sonuç burada gösterilecek.")
        return

    raw = captured.getvalue()
    digest = sha256(raw).hexdigest()
    cached = st.session_state.get("demo_result")
    if cached is None or cached[0] != digest:
        try:
            with Image.open(BytesIO(raw)) as loaded:
                if loaded.width * loaded.height > 24_000_000:
                    raise ValueError("Görüntü çok büyük; 24 megapikselden küçük bir kare kullan.")
                image = ImageOps.exif_transpose(loaded).convert("RGB")
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            st.session_state.pop("demo_result", None)
            st.error("Görüntü okunamadı: " + str(exc))
            return
        try:
            with st.spinner("Tek kare analiz ediliyor…"):
                estimator, lock = model()
                try:
                    with lock:
                        pose = estimator.predict(np.asarray(image))
                except RuntimeError as exc:
                    if "did not detect a pose" not in str(exc):
                        raise
                    decisions = [Decision(n, "NOT_COMPUTABLE", "no_pose") for n in ANGLES]
                    annotated = image
                    elapsed = None
                else:
                    decisions, common, observed = analyze_pose(pose, image.width, image.height)
                    annotated = overlay(image, common, observed)
                    elapsed = pose.inference_ms
            cached = (digest, annotated, decisions, elapsed)
            st.session_state["demo_result"] = cached
        except Exception as exc:
            st.session_state.pop("demo_result", None)
            st.error("Analiz tamamlanamadı: " + str(exc))
            return

    _, annotated, decisions, elapsed = cached
    with col_result:
        st.image(annotated, caption="Tahmin edilen 2B iskelet (kabul garantisi değil)", use_container_width=True)
        st.subheader("Ölçüm bazlı sonuçlar")
        rows = [{
            "Ölçüm": ANGLES[d.name][0],
            "Açı": f"{d.reported_value:.1f}°" if d.reported_value is not None else "—",
            "Risk": f"{d.risk:.3f}" if d.risk is not None else "—",
            "Pilot eşik": f"{d.threshold:.3f}" if d.threshold is not None else "—",
            "Karar": STATUS[d.status],
            "Gerekçe": REASONS[d.reason],
        } for d in decisions]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        if elapsed is not None:
            st.caption(f"Bu karede model çıkarımı: {elapsed:.0f} ms (arayüz dahil değil).")
        st.caption("Açılar yalnız KABUL durumunda gösterilir. Anlık gerçek hata, doğruluk yüzdesi, "
                   "yük dağılımı, CoP veya GRF hesaplanmaz. Bileşenler mevcutsa C–V–G–U; "
                   "V yoksa C–G–U sabit pilot profili kullanılır.")
    if st.button("Sonucu temizle"):
        st.session_state.pop("demo_result", None)
        st.rerun()


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
