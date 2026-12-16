"""RGB-only per-frame geometry review; independent of reference overlays.

Records are separate from the existing alignment journal. Approval is never
inferred from camera labels or reference coordinates. The review concerns
comparability of *projected 2D* left/right knee angles, not 3D anatomy.
"""
from __future__ import annotations
import hashlib
import math

import cv2
import numpy as np
from physioload.reference_review import atomic_json, read_json

REVIEW_FILENAME = "independent_geometry_review.json"
METHOD = "rgb_only_geometry_review_v1"


def rgb_only_evidence(session, key):
    _, _, content, digest = session.evidence(key)
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[1] % 2:
        raise ValueError("Invalid RGB/overlay evidence layout")
    rgb = image[:, :image.shape[1] // 2]
    ok, encoded = cv2.imencode(".png", rgb)
    if not ok:
        raise ValueError("Cannot encode RGB-only evidence")
    raw = encoded.tobytes()
    # Bind exact source JPEG + deterministic left-half transformation; PNG encoder
    # output bytes can vary between OpenCV/zlib versions on local and Colab.
    return raw, digest, hashlib.sha256(b"rgb_left_half_v1\0" + content).hexdigest()


def save_geometry_review(session, key, *, reviewer, bilateral, notes,
                         deviation=None, deviation_basis="", source=""):
    if key not in session.records or not session.eligible(session.records[key]):
        raise ValueError("Frame must have a valid original alignment review")
    reviewer, notes = str(reviewer).strip(), str(notes).strip()
    if not reviewer or not notes or bilateral not in {"yes", "no", "unknown"}:
        raise ValueError("Reviewer, specific observation and bilateral decision required")
    degree = None
    if deviation is not None and str(deviation).strip():
        degree = float(str(deviation).replace(",", "."))
        if not math.isfinite(degree) or not 0 <= degree <= 180:
            raise ValueError("Invalid camera deviation")
        if source not in {"known_camera_plane", "rgb_only_review"} or not str(deviation_basis).strip():
            raise ValueError("Independent measurement/estimation method and evidence required")
    else:
        source, deviation_basis = "", ""
    _, digest, rgb_digest = rgb_only_evidence(session, key)
    path = session.directory / REVIEW_FILENAME
    payload = read_json(path, {"schema": 1, "records": {}})
    payload["records"][key] = dict(method=METHOD, reviewer=reviewer, notes=notes,
        bilateral=bilateral, deviation_deg=degree, deviation_source=source,
        deviation_basis=str(deviation_basis).strip(), evidence_sha256=digest,
        rgb_sha256=rgb_digest)
    atomic_json(path, payload)


def load_geometry_records(session):
    path = session.directory / REVIEW_FILENAME
    payload = read_json(path, {"schema": 1, "records": {}})
    if payload.get("schema") != 1:
        raise ValueError("Unknown geometry review schema")
    valid = {}
    # Journals retain reviews across queue rebuilds; only current reviewable
    # frames can be revalidated. Keep historical records on disk unchanged.
    active_keys = set(session.rows.key)
    for key, record in payload["records"].items():
        if (key not in active_keys or key not in session.records
                or not session.eligible(session.records[key])
                or record.get("method") != METHOD or not record.get("reviewer")
                or not record.get("notes") or record.get("bilateral") not in {"yes", "no", "unknown"}):
            continue
        _, digest, rgb_digest = rgb_only_evidence(session, key)
        if (digest == record.get("evidence_sha256") and rgb_digest == record.get("rgb_sha256")):
            valid[key] = record
    return valid


def show_geometry_panel(session, selected_keys=()):
    """Prioritize the existing main/reserve set. Never display reference overlay."""
    import ipywidgets as w
    from IPython.display import display
    selected = set(selected_keys)
    keys = [k for k in session.rows.key if k in session.records and session.eligible(session.records[k])]
    load_existing = read_json(session.directory / REVIEW_FILENAME, {"records": {}})["records"]
    keys.sort(key=lambda k: (k not in selected, k in load_existing))
    if not keys:
        raise ValueError("No eligible reviewed frames")
    dropdown = w.Dropdown(options=[(f"{i+1}: {k}", k) for i,k in enumerate(keys)], description="Kare")
    image = w.Image(format="png", layout=w.Layout(width="850px"))
    reviewer = w.Text(description="İnceleyen")
    bilateral = w.Dropdown(description="Diz çift taraf", options=[("Belirsiz","unknown"),("Uygun","yes"),("Uygun değil","no")])
    notes = w.Textarea(description="RGB kanıtı", placeholder="Her iki kalça/diz/ayak bileği, örtülme, izdüşüm karşılaştırılabilirliği")
    deviation = w.Text(description="Sapma (°)", placeholder="Bağımsız sayısal kanıt yoksa boş")
    source = w.Dropdown(description="Açı kaynağı", options=[("Yok",""),("Bilinen kamera ve düzlem","known_camera_plane"),("RGB bağımsız kestirim","rgb_only_review")])
    basis = w.Textarea(description="Açı kanıtı", placeholder="Ölçüm/kestirim yöntemi ve bağımsız kanıt; referans kullanma")
    status = w.Label()
    save = w.Button(description="Kaydet ve ilerle", button_style="success")
    def refresh(*_):
        key = dropdown.value
        raw, _, _ = rgb_only_evidence(session, key)
        image.value = raw
        old = read_json(session.directory / REVIEW_FILENAME, {"records": {}})["records"].get(key, {})
        bilateral.value = old.get("bilateral", "unknown")
        notes.value = old.get("notes", "")
        reviewer.value = old.get("reviewer", reviewer.value)
        deviation.value = "" if old.get("deviation_deg") is None else str(old["deviation_deg"])
        source.value = old.get("deviation_source", "")
        basis.value = old.get("deviation_basis", "")
        status.value = f"{len(read_json(session.directory / REVIEW_FILENAME, {'records': {}})['records'])} bağımsız inceleme"
    def on_save(_):
        try:
            save_geometry_review(session, dropdown.value, reviewer=reviewer.value,
                bilateral=bilateral.value, notes=notes.value, deviation=deviation.value,
                source=source.value, deviation_basis=basis.value)
            if dropdown.index + 1 < len(keys):
                dropdown.index += 1
            else:
                refresh()
        except (ValueError, OSError, KeyError) as exc:
            status.value = str(exc)
    dropdown.observe(refresh, names="value")
    save.on_click(on_save)
    refresh()
    display(w.VBox([dropdown, image, reviewer, bilateral, notes, deviation, source, basis, save, status]))
