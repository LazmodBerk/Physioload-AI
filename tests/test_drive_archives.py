from __future__ import annotations

import pytest

from physioload.dataset_sources import ARCHIVE_SPECS
from physioload.drive_archives import (
    drive_folder_id,
    locate_mounted_drive_archives,
    match_drive_archive_listing,
)


def _items():
    return [
        {"id": spec.drive_file_id, "name": spec.filename, "size": str(spec.expected_size)}
        for spec in ARCHIVE_SPECS
    ]


def test_extracts_folder_id_from_shared_url():
    value = "https://drive.google.com/drive/u/0/folders/1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh"
    assert drive_folder_id(value) == "1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh"


def test_matches_expected_archive_names_and_sizes():
    matched = match_drive_archive_listing(_items())
    assert set(matched) == {spec.filename for spec in ARCHIVE_SPECS}


def test_rejects_wrong_drive_archive_size():
    items = _items()
    items[0]["size"] = "1"
    with pytest.raises(ValueError, match="boyutu uyuşmuyor"):
        match_drive_archive_listing(items)


def test_rejects_missing_drive_archive():
    with pytest.raises(FileNotFoundError, match="arşiv yok"):
        match_drive_archive_listing(_items()[:1])


def test_locates_archives_in_mounted_drive_tree(tmp_path):
    archive_dir = tmp_path / "PhysioLoad_AI_Project" / "data" / "archives"
    archive_dir.mkdir(parents=True)
    for spec in ARCHIVE_SPECS:
        (archive_dir / spec.filename).touch()

    found = locate_mounted_drive_archives([tmp_path], max_depth=4)

    assert found == {spec.dataset: archive_dir / spec.filename for spec in ARCHIVE_SPECS}
