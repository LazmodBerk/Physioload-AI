"""Manual, resumable frame review. No automatic scientific approvals."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

POSES = {
    "standing": "Ayakta / nötr duruş",
    "squat": "Çömelme",
    "lunge": "Hamle / lunge",
    "seated": "Oturma",
    "trunk_flexion": "Gövde öne eğik",
    "arms_raised": "Kollar yukarıda",
    "other": "Diğer / tanımlı sınıf dışında",
    "unknown": "Belirsiz",
}
VIEWS = {"front": "Önden", "side": "Yandan", "back": "Arkadan",
         "oblique": "Çapraz (eski)", "front_oblique": "Ön çapraz", "back_oblique": "Arka çapraz", "unknown": "Belirsiz"}
METHOD = "manual_frame_rgb_reference_overlay_review_v1"


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else default


class ReviewSession:
    """One atomic journal per reviewer session; exports are derived, never guessed."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.journal = self.directory / "manual_review_journal.json"
        self.camera_output = self.directory / "camera_view_map.reviewed.json"
        self.pose_output = self.directory / "pose_label_map.reviewed.json"
        self.rows = pd.read_csv(self.directory / "frame_evidence_queue.csv")
        self.rows = self.rows[self.rows.status.eq("review_required")].reset_index(drop=True)
        self.rows["key"] = self.rows.image_id.astype(str) + "::" + self.rows.sample_frame.astype(int).astype(str)
        if self.rows.empty or self.rows.key.duplicated().any():
            raise ValueError("No valid unique frame review entries")
        self.camera_templates = read_json(self.directory / "camera_view_map.template.json")["views"]
        self.pose_templates = read_json(self.directory / "pose_label_map.template.json")["pose_labels"]
        self.records = read_json(self.journal, {"schema": 1, "records": {}})["records"]

    def evidence(self, key):
        row = self.rows[self.rows.key.eq(key)].iloc[0]
        token = hashlib.sha256(key.encode()).hexdigest()[:24]
        path = self.directory / "frame_evidence" / (token + ".jpg")
        if Path(row.review_path).name != path.name:
            raise ValueError("Frame queue identity mismatch")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        for templates in (self.camera_templates, self.pose_templates):
            if templates.get(key, {}).get("review_sha256") != digest:
                raise ValueError("Image hash differs from the original template; do not approve")
        return row, path, content, digest

    @staticmethod
    def eligible(record):
        return (record["alignment"] == "yes" and record["pose"] not in {"unknown", "other"}
                and record["view"] != "unknown" and record["visibility"] == "yes"
                and record["plane"] == "yes")

    def save(self, key, *, reviewer, alignment, pose, view, visibility, plane,
             bilateral, notes, deviation="", deviation_basis="", reference_suggestion=None):
        reviewer, notes, deviation_basis = (str(x).strip() for x in (reviewer, notes, deviation_basis))
        if not reviewer or not notes:
            raise ValueError("İnceleyen kişi ve kareye özel gözlem açıklaması zorunlu.")
        for name, value in (("alignment", alignment), ("visibility", visibility),
                            ("plane", plane), ("bilateral", bilateral)):
            if value not in {"yes", "no", "unknown"}:
                raise ValueError("Invalid " + name)
        if pose not in POSES or view not in VIEWS:
            raise ValueError("Duruş ve kamera etiketi geçersiz.")
        if bilateral == "yes" and (plane != "yes" or visibility != "yes"):
            raise ValueError("İki tarafın karşılaştırılması için düzlem ve görünürlük uygun olmalı.")
        degree = None
        if str(deviation).strip():
            degree = float(str(deviation).strip().replace(",", "."))
            if not math.isfinite(degree) or not 0 <= degree <= 180 or not deviation_basis:
                raise ValueError("Sapma 0–180 derece ve gerekçeli olmalı; bilinmiyorsa boş bırak.")
            if view == "unknown":
                raise ValueError("Kamera görünümü belirsizken derece girilemez.")
        row, path, _, digest = self.evidence(key)
        record = dict(key=key, reviewer=reviewer, method=METHOD,
                      reviewed_utc=datetime.now(timezone.utc).isoformat(),
                      dataset=str(row.dataset), subject_id=str(row.subject_id),
                      review_path=str(path), review_sha256=digest,
                      alignment=alignment, pose=pose, view=view, visibility=visibility,
                      plane=plane, bilateral=bilateral, notes=notes,
                      deviation_deg=degree, deviation_basis=deviation_basis)
        # Reload before writing so a stale in-memory view cannot discard prior saves.
        latest = read_json(self.journal, {"schema": 1, "records": {}})["records"]
        if reference_suggestion is not None:
            from physioload.design_extended import reference_selection_metadata
            metadata = reference_selection_metadata(reference_suggestion)
            if metadata:
                record["reference_selection"] = metadata
        elif "reference_selection" in latest.get(key, {}):
            record["reference_selection"] = latest[key]["reference_selection"]
        latest[key] = record
        atomic_json(self.journal, {"schema": 1, "records": latest})
        self.records = latest
        return record

    def summary(self):
        keys = set(self.rows.key)
        reviewed = [v for k, v in self.records.items() if k in keys]
        accepted = [r for r in reviewed if self.eligible(r)]
        result = {"queue": len(keys), "reviewed": len(reviewed), "remaining": len(keys)-len(reviewed),
                  "eligible_review": len(accepted),
                  "subjects": len({r["subject_id"] for r in accepted}),
                  "poses": len({r["pose"] for r in accepted}),
                  "views": len({r["view"] for r in accepted}),
                  "with_view_deviation": sum(r["deviation_deg"] is not None for r in accepted)}
        return result

    def export(self):
        """Recheck hashes, export both maps from one authoritative review journal."""
        self.records = read_json(self.journal, {"schema": 1, "records": {}})["records"]
        cameras, poses = {}, {}
        for key in self.rows.key:
            record = self.records.get(key)
            if record is None:
                continue
            row, path, _, digest = self.evidence(key)
            if digest != record["review_sha256"]:
                raise ValueError("Reviewed evidence changed: " + key)
            common = {"review_path": str(path), "review_sha256": digest,
                      "reviewer": record["reviewer"], "method": record["method"],
                      "reviewed_utc": record["reviewed_utc"]}
            ok = self.eligible(record)
            notes = record["notes"]
            cameras[key] = {**common, "label": record["view"],
                "view_verified": ok, "view_evidence": notes if ok else "",
                "rgb_alignment_verified": ok, "alignment_evidence": notes if ok else "",
                "fit3d_overlay_verified": ok and row.dataset == "Fit3D",
                "fit3d_overlay_evidence": notes if ok and row.dataset == "Fit3D" else "",
                "deviation_deg": record["deviation_deg"],
                "deviation_basis": record["deviation_basis"],
                "plane_valid": record["plane"] == "yes",
                "bilateral_comparable": record["bilateral"] == "yes",
                "visibility_review": record["visibility"]}
            if record.get("reference_selection"):
                cameras[key]["reference_selection"] = record["reference_selection"]
            poses[key] = {**common, "label": record["pose"], "verified": ok,
                          "evidence": notes if ok else ""}
        atomic_json(self.camera_output, {"views": cameras})
        atomic_json(self.pose_output, {"pose_labels": poses})
        return self.camera_output, self.pose_output
