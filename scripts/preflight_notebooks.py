"""Validate the external inputs for the v1 static research notebooks."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physioload_env import DEFAULT_VERSION, validate_processed_version
from physioload.dataset_sources import ARCHIVE_SPECS


def load_optional_mapping(name: str) -> dict:
    value = os.environ.get(name, "").strip()
    if not value:
        return {}
    path = Path(value).expanduser()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{name}: JSON nesnesi gerekli")
    for wrapper in ("views", "camera_views", "labels", "pose_labels", "annotations"):
        if isinstance(payload.get(wrapper), dict):
            payload = payload[wrapper]
            break
    mapping = {key: item for key, item in payload.items() if not key.startswith("_")}
    if not mapping:
        raise ValueError(f"{name}: gerçek kayıt içermeli; örnek dosya tek başına yeterli değil")
    return mapping


def validate_views(views: dict) -> None:
    for key, item in views.items():
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            item = {"deviation_deg": item}
        if not isinstance(item, dict) or not item:
            raise ValueError(f"Kamera kaydı nesne veya sayısal derece olmalı: {key}")
        for field in ("plane_valid", "bilateral_comparable", "fit3d_overlay_verified", "rgb_alignment_verified", "view_verified"):
            if field in item and item[field] is not None and not isinstance(item[field], bool):
                raise ValueError(f"{key}: {field} boolean veya null olmalı")
        for field, lower, upper in (("deviation_deg", 0, 180), ("fps", 0, math.inf)):
            value = item.get(field)
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not lower <= value <= upper
                    or (field == "fps" and value == 0)):
                raise ValueError(f"{key}: geçersiz {field}")
        label = item.get("label")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError(f"{key}: geçersiz kamera etiketi")

        for flag, evidence in (("view_verified", "view_evidence"),
                               ("fit3d_overlay_verified", "fit3d_overlay_evidence"),
                               ("rgb_alignment_verified", "alignment_evidence")):
            value = item.get(evidence)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key}: {evidence} boş olmayan metin olmalı")
            if item.get(flag) is True and not value:
                raise ValueError(f"{key}: {flag} için gerçek inceleme kanıtı gerekli")
        if item.get("view_verified") is True and not label:
            raise ValueError(f"{key}: doğrulanmış görünüm etiketi gerekli")


def validate_poses(poses: dict) -> None:
    for key, item in poses.items():
        if not isinstance(item, dict) or not isinstance(item.get("verified"), bool):
            raise ValueError(f"{key}: label, verified ve evidence alanlı duruş nesnesi gerekli")
        label, evidence = item.get("label"), item.get("evidence")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError(f"{key}: geçersiz duruş etiketi")
        if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
            raise ValueError(f"{key}: geçersiz inceleme kaydı")
        if item["verified"] and (not label or not evidence or label.lower().startswith(("unknown", "geometry_group"))):
            raise ValueError(f"{key}: doğrulanmış semantik etiket ve kanıt gerekli")


def validate_protocol(name: str, defaults: dict) -> dict:
    override = load_optional_mapping(name)
    unknown = set(override) - set(defaults)
    if unknown:
        raise ValueError(f"{name}: bilinmeyen alanlar: {sorted(unknown)}")
    merged = {**defaults, **override}
    if not isinstance(merged["confirmed_on_development"], bool):
        raise ValueError(f"{name}: confirmed_on_development boolean olmalı")
    if merged["confirmed_on_development"] and not str(override.get("justification", "")).strip():
        raise ValueError(f"{name}: geliştirmede onaylanan protokol için gerekçe gerekli")
    for field, default in defaults.items():
        value = merged[field]
        if isinstance(default, bool) or not isinstance(default, (int, float)):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name}: {field} sonlu sayı olmalı")
        if isinstance(default, int) and not isinstance(value, int):
            raise ValueError(f"{name}: {field} tam sayı olmalı")
        if field == "mpi_image_index_base":
            if value not in (0, 1):
                raise ValueError(f"{name}: {field} 0 veya 1 olmalı")
        elif value <= 0:
            raise ValueError(f"{name}: {field} pozitif olmalı")
    return merged


def main() -> None:
    import yaml
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    version = os.environ.get("PHYSIOLOAD_PROCESSED_VERSION", DEFAULT_VERSION)
    validate_processed_version(version)
    if version in {"v2_split844_research_audit", "v2_split844", "v5_static_research", "v4"}:
        raise ValueError("Bu protokol için yeni işlenmiş veri sürümü gerekli; ham v2 korunur")
    access = json.loads((ROOT / "configs/dataset_access.v2.json").read_text(encoding="utf-8"))
    for spec in ARCHIVE_SPECS:
        if not access["datasets"][spec.dataset]["access_confirmed"]:
            raise RuntimeError(f"Erişim onayı eksik: {spec.dataset}")
    cache = Path(os.environ.get("PHYSIOLOAD_DATA_CACHE", "/content/physioload-data" if Path("/content").exists() else str(Path.home() / ".cache/physioload"))).expanduser()
    archive_root = Path(os.environ.get("PHYSIOLOAD_DATASET_ARCHIVE_ROOT", str(cache / "archives" if Path("/content").exists() else ROOT / "data/archives"))).expanduser()
    raw_version = os.environ.get("PHYSIOLOAD_RAW_VERSION", "v2")
    if not raw_version or raw_version in {".", ".."} or "/" in raw_version or "\\" in raw_version:
        raise ValueError("Ham veri sürümü basit dizin adı olmalı")
    raw_root = cache / "data/raw" / raw_version
    for spec in ARCHIVE_SPECS:
        path = archive_root / spec.filename
        if path.is_file():
            if path.stat().st_size != spec.expected_size:
                raise ValueError(f"Arşiv boyutu uyuşmuyor: {path}")
        else:
            dataset_dir = raw_root / spec.filename.split(".tar")[0]
            if not dataset_dir.is_dir():
                print(f"UYARI: {spec.filename} yerelde yok; 01 için bağlı Drive/arşiv yolunu hazırlayın.")
    views = load_optional_mapping("PHYSIOLOAD_CAMERA_VIEW_MAP")
    validate_views(views)
    poses = load_optional_mapping("PHYSIOLOAD_POSE_LABEL_MAP")
    validate_poses(poses)
    static = validate_protocol("PHYSIOLOAD_STATIC_PROTOCOL", config["static_protocol"])
    quality = validate_protocol("PHYSIOLOAD_QUALITY_PROTOCOL", config["quality_protocol"])
    for field in ("fixed_pilot_acceptance_risk", "minimum_coverage"):
        if not 0 < quality[field] <= 1:
            raise ValueError(f"{field}: (0, 1] gerekli")
    fractions = quality["coverage_fractions"]
    if not isinstance(fractions, list) or not fractions or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x <= 1 for x in fractions):
        raise ValueError("coverage_fractions: (0, 1] aralığında liste gerekli")
    if quality["minimum_validation_subjects"] < 3 or quality["minimum_classification_subjects"] < 5:
        raise ValueError("Bağımsız kişi alt sınırı azaltılamaz")
    load_optional_mapping("PHYSIOLOAD_VERIFIED_LOAD_MAP")
    actual = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    configured = os.environ.get("PHYSIOLOAD_GIT_COMMIT", "").strip()
    if not (actual or configured) or (actual and configured and not actual.startswith(configured)):
        raise RuntimeError("Geçerli kaynak Git commit kaydı gerekli")
    print("Ön denetim tamamlandı; veri uygunluğu henüz doğrulanmış değildir.")
    print("Sürüm:", version, "Git:", configured or actual)
    print("Kamera override kaydı:", len(views), "Semantik duruş override kaydı:", len(poses))
    if not views:
        print("Kamera görünümü doğrulanmadı; kimlik kayıtlı kalır ancak hedefe sayılmaz.")
    if not poses:
        print("Semantik duruşlar doğrulanmadı; unknown olarak kalır.")
    if not static["confirmed_on_development"] or not quality["confirmed_on_development"]:
        print("Başlangıç protokolleri pilot; açık geliştirme onayı ve gerekçe olmadan nihai sayılmaz.")


if __name__ == "__main__":
    main()
