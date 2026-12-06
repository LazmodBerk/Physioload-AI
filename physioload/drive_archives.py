"""Download licensed archives from an authenticated Google Drive folder.

The downloader is used only in the user's Colab runtime. Dataset bytes stay in
the temporary runtime cache and are never added to Git or public artifacts.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from physioload.dataset_sources import ARCHIVE_SPECS, ArchiveSpec


DRIVE_FOLDER_PATTERN = re.compile(r"(?:/folders/)?([A-Za-z0-9_-]{20,})")
DRIVE_SOURCE_MANIFEST = ".physioload-drive-source.json"


def drive_folder_id(value: str) -> str:
    """Extract a Google Drive folder ID from a URL or a bare ID."""

    match = DRIVE_FOLDER_PATTERN.search(value.strip())
    if match is None:
        raise ValueError(f"geçersiz Google Drive klasör URL/kimliği: {value!r}")
    return match.group(1)


def match_drive_archive_listing(
    items: Iterable[dict[str, Any]],
    specs: Iterable[ArchiveSpec] = ARCHIVE_SPECS,
) -> dict[str, dict[str, Any]]:
    """Match an API listing to the expected archive names and exact sizes."""

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_name.setdefault(str(item.get("name", "")), []).append(item)

    matched: dict[str, dict[str, Any]] = {}
    for spec in specs:
        candidates = by_name.get(spec.filename, [])
        if not candidates:
            raise FileNotFoundError(f"Drive klasöründe arşiv yok: {spec.filename}")
        if len(candidates) != 1:
            raise ValueError(f"Drive klasöründe yinelenen arşiv adı: {spec.filename}")
        item = candidates[0]
        try:
            size = int(item["size"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Drive arşiv boyutu okunamadı: {spec.filename}") from error
        if size != spec.expected_size:
            raise ValueError(
                f"Drive arşiv boyutu uyuşmuyor ({spec.filename}): "
                f"beklenen {spec.expected_size}, bulunan {size}"
            )
        if not str(item.get("id", "")).strip():
            raise ValueError(f"Drive dosya kimliği eksik: {spec.filename}")
        matched[spec.filename] = item
    return matched


def _authenticated_drive_service():
    try:
        from google.colab import auth
        from googleapiclient.discovery import build
    except ImportError as error:  # pragma: no cover - only exercised in Colab
        raise RuntimeError(
            "Doğrudan Drive klasörü indirmesi Google Colab ve google-api-python-client gerektirir"
        ) from error

    auth.authenticate_user()
    return build("drive", "v3", cache_discovery=False)


def _list_folder(service, folder_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        response = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken,files(id,name,size,mimeType,md5Checksum)",
                pageSize=1000,
                pageToken=page_token,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
            .execute()
        )
        items.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            return items


def download_drive_folder_archives(
    folder_url_or_id: str,
    destination: Path,
    *,
    service=None,
) -> dict[str, Path]:
    """Download the two licensed archives into a temporary local cache."""

    folder_id = drive_folder_id(folder_url_or_id)
    service = service or _authenticated_drive_service()
    matched = match_drive_archive_listing(_list_folder(service, folder_id))
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    try:
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError as error:  # pragma: no cover - only exercised in Colab
        raise RuntimeError("google-api-python-client indirme bileşeni bulunamadı") from error

    downloaded: dict[str, Path] = {}
    provenance: dict[str, Any] = {"folder_id": folder_id, "files": {}}
    for spec in ARCHIVE_SPECS:
        item = matched[spec.filename]
        target = destination / spec.filename
        if target.is_file() and target.stat().st_size == spec.expected_size:
            print(f"Drive arşivi yerel cache'te yeniden kullanılıyor: {target}")
        else:
            partial = target.with_name(target.name + ".partial")
            partial.unlink(missing_ok=True)
            request = service.files().get_media(
                fileId=item["id"],
                supportsAllDrives=True,
            )
            try:
                with partial.open("wb") as stream:
                    downloader = MediaIoBaseDownload(
                        stream,
                        request,
                        chunksize=64 * 1024 * 1024,
                    )
                    done = False
                    last_percent = -1
                    while not done:
                        status, done = downloader.next_chunk()
                        if status is not None:
                            percent = int(status.progress() * 100)
                            if percent >= last_percent + 5 or done:
                                print(f"{spec.filename}: %{percent}")
                                last_percent = percent
                if partial.stat().st_size != spec.expected_size:
                    raise OSError(
                        f"eksik Drive indirmesi ({spec.filename}): "
                        f"{partial.stat().st_size}/{spec.expected_size} bayt"
                    )
                os.replace(partial, target)
            except Exception:
                partial.unlink(missing_ok=True)
                raise
        downloaded[spec.filename] = target
        provenance["files"][spec.filename] = {
            "drive_file_id": item["id"],
            "size": spec.expected_size,
            "local_path": str(target),
        }

    (destination / DRIVE_SOURCE_MANIFEST).write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return downloaded
