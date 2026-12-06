"""Validate required external inputs before the real-data notebook run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ACTIVE_ARCHIVES = ("fit3d.tar.gz", "mpi_inf_3dhp.tar")


def _required_text(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} tanımlanmalıdır")
    return value


def _load_mapping(name: str) -> dict[str, object]:
    path = Path(_required_text(name)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name} dosyası bulunamadı: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = {
        str(key): value
        for key, value in payload.items()
        if not str(key).startswith("_")
    }
    if not values:
        raise RuntimeError(f"{name} gerçek, doğrulanmış kayıt içermelidir")
    if any(value is None or str(value).strip() == "" for value in values.values()):
        raise RuntimeError(f"{name} boş/null değer içeremez")
    return values


def _validate_git_commit() -> str:
    configured = os.environ.get("PHYSIOLOAD_GIT_COMMIT", "").strip()
    try:
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        actual = ""
    commit = configured or actual
    if not commit or commit == "(unknown)":
        raise RuntimeError("Gerçek Git commit kaydı gerekli")
    if actual and configured and configured != actual:
        raise RuntimeError("PHYSIOLOAD_GIT_COMMIT mevcut checkout ile eşleşmiyor")
    return commit


def main() -> None:
    archive_root = Path(
        os.environ.get(
            "PHYSIOLOAD_DATASET_ARCHIVE_ROOT",
            "/content/physioload-data/archives",
        )
    ).expanduser()
    missing = [name for name in ACTIVE_ARCHIVES if not (archive_root / name).is_file()]
    if missing:
        folder_url = os.environ.get(
            "PHYSIOLOAD_DRIVE_ARCHIVE_FOLDER_URL",
            "https://drive.google.com/drive/u/0/folders/1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh",
        ).strip()
        if not folder_url:
            raise FileNotFoundError(f"Aktif veri arşivleri eksik: {missing}")
        from physioload.drive_archives import drive_folder_id

        folder_id = drive_folder_id(folder_url)
        print(
            "Yerel/bağlı arşivler henüz yok; 01 notebooku Drive klasöründen indirecek:",
            folder_id,
        )

    license_evidence = os.environ.get("PHYSIOLOAD_LICENSE_EVIDENCE", "").strip()
    if not license_evidence:
        access_record = ROOT / "configs" / "dataset_access.v2.json"
        if not access_record.is_file():
            raise RuntimeError("PHYSIOLOAD_LICENSE_EVIDENCE veya sürümlü erişim kaydı gerekli")
        license_evidence = str(access_record)
    pose_map_path = os.environ.get("PHYSIOLOAD_POSE_LABEL_MAP", "").strip()
    pose_labels = _load_mapping("PHYSIOLOAD_POSE_LABEL_MAP") if pose_map_path else {}
    camera_views = _load_mapping("PHYSIOLOAD_CAMERA_VIEW_MAP")
    if pose_labels and len({str(value) for value in pose_labels.values()}) < 3:
        raise RuntimeError("En az üç doğrulanmış statik duruş etiketi gerekli")
    for key, value in camera_views.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise RuntimeError(f"Kamera sapması sayısal olmalıdır: {key}")
        if not 0.0 <= float(value) <= 180.0:
            raise RuntimeError(f"Kamera sapması [0, 180] derece aralığında olmalıdır: {key}")

    commit = _validate_git_commit()
    print("Notebook öncesi kontroller başarılı.")
    print("Aktif arşivler:", ", ".join(ACTIVE_ARCHIVES))
    print("Erişim kaydı:", license_evidence)
    print(
        "Duruş kaynağı:",
        f"{len(pose_labels)} doğrulanmış manuel etiket"
        if pose_labels
        else "03 notebookunda otomatik landmark-geometri gruplaması",
    )
    print("Kamera kayıtları:", len(camera_views))
    print("Git commit:", commit)


if __name__ == "__main__":
    main()
